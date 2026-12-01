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
	"k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts/mocks"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	"github.com/llm-d/llm-d-router/pkg/epp/handlers"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

type dispatchScoreProbe func()

func (dispatchScoreProbe) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "dispatch-score-probe", Name: "probe"}
}

func (probe dispatchScoreProbe) PreRequest(context.Context, *fwksched.InferenceRequest, *fwksched.SchedulingResult) error {
	probe()
	return nil
}

func TestUtilizationReservationHandoffDuringPreRequest(t *testing.T) {
	ctx := t.Context()
	opts := runserver.NewOptions()
	opts.PoolName = testPoolName
	opts.ConfigText = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates: [flowControl]
plugins:
- type: inflight-load-producer
  name: first
- type: inflight-load-producer
  name: selected
- type: utilization-detector
  name: queue
  parameters:
    inFlightLoadProducerName: selected
    queueDepthThreshold: 2
    metricsStalenessThreshold: 1h
- type: max-saturation-detector
  name: gate
  parameters:
    detectors: [queue]
flowControl:
  saturationDetector:
    pluginRef: gate
`
	r := NewRunner()
	raw, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)
	ds := datastore.NewDatastore(ctx, r.setupMetricsCollection(opts))
	cfg, err := r.parseConfigurationPhaseTwo(ctx, raw, ds, opts.RefreshMetricsInterval)
	require.NoError(t, err)

	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:      types.NamespacedName{Namespace: "default", Name: "server"},
		Address: "127.0.0.1",
		Port:    "8000",
	}, &fwkdl.Metrics{UpdateTime: time.Now()})
	pool := []fwkdl.Endpoint{ep}
	candidates := &mocks.MockEndpointCandidates{Candidates: pool}
	_, admission, _, _ := r.initAdmissionControl(ctx, opts, cfg, candidates, "")
	first := r.PluginHandle.Plugin("first").(*inflightload.InFlightLoadProducer)
	selected := r.PluginHandle.Plugin("selected").(*inflightload.InFlightLoadProducer)
	for _, p := range []*inflightload.InFlightLoadProducer{first, selected} {
		require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
	}

	var scores []float64
	probe := dispatchScoreProbe(func() {
		scores = append(scores, cfg.SaturationDetector.Saturation(ctx, pool))
	})
	// Sample in a later hook while the director still holds its final release.
	hooks := requestcontrol.NewConfig().WithPreRequestPlugins(first, probe, selected, probe)
	dir := requestcontrol.NewDirectorWithConfig(ds, scheduling.NewSchedulerWithConfig(cfg.SchedulerConfig), admission, candidates, hooks, opts.PoolName)
	req := &handlers.RequestContext{Request: &handlers.Request{ID: "request"}}
	_, err = dir.HandleRequest(ctx, req, &fwkrequest.InferenceRequestBody{Model: "m"})
	require.NoError(t, err)
	require.Equal(t, []float64{0.5, 0.5}, scores, "the selected producer takes over the one pending queue unit")
}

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
