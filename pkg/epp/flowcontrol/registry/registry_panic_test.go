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

package registry

import (
	"context"
	"strings"
	"testing"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

func TestFlowRegistry_FairnessNewStateStartupPanicPropagates(t *testing.T) {
	defaults := newTestPriorityBandPolicyDefaults()
	cfg, err := NewConfig(defaults, WithPriorityBand(&PriorityBandConfig{
		Priority: 0,
		FairnessPolicy: &fwkfcmocks.MockFairnessPolicy{
			TypedNameV:   fwkplugin.TypedName{Type: "fair", Name: "boom"},
			NewStateFunc: func(context.Context) any { panic("state boom") },
		},
	}))
	require.NoError(t, err)

	assert.PanicsWithValue(t, "state boom", func() {
		NewFlowRegistry(cfg, logr.Discard())
	})
}

func TestFlowRegistry_FairnessNewStateDynamicPanicRetriesOnRequest(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	t.Cleanup(metrics.Reset)

	shouldPanic := false
	wantState := struct{ ready bool }{ready: true}
	defaults := newTestPriorityBandPolicyDefaults()
	cfg, err := NewConfig(defaults, WithDefaultPriorityBand(&PriorityBandConfig{
		FairnessPolicy: &fwkfcmocks.MockFairnessPolicy{
			TypedNameV: fwkplugin.TypedName{Type: "fair", Name: "boom"},
			NewStateFunc: func(context.Context) any {
				if shouldPanic {
					panic("state boom")
				}
				return &wantState
			},
		},
	}))
	require.NoError(t, err)

	logs := &strings.Builder{}
	fr := NewFlowRegistry(cfg, logutil.NewTestLoggerWithWriter(logs))

	// Dynamic provisioning recovers, unlocks fr.mu, and does not publish a band with nil state.
	shouldPanic = true
	fr.ApplyDesiredPriorities(map[int]struct{}{10: {}})
	_, err = fr.PriorityBandAccessor(10)
	require.ErrorIs(t, err, contracts.ErrPriorityBandNotFound)
	assert.NotContains(t, fr.AllOrderedPriorityLevels(), 10)
	assert.Contains(t, logs.String(), "Plugin panicked")

	// While NewState still panics, a request retries and gets a panic error without falling back to band 0.
	key := flowcontrol.FlowKey{ID: "flow-a", Priority: 10}
	called := false
	err = fr.WithConnection(key, func(contracts.ActiveFlowConnection) error {
		called = true
		return nil
	})
	require.Error(t, err)
	assert.False(t, called)
	assert.NotErrorIs(t, err, contracts.ErrPriorityBandNotFound)
	assert.ErrorContains(t, err, "FairnessPolicy plugin boom/fair panicked")
	assert.NotContains(t, err.Error(), "state boom")

	// Once NewState recovers, the next request provisions the band with its state and proceeds.
	shouldPanic = false
	err = fr.WithConnection(key, func(contracts.ActiveFlowConnection) error {
		called = true
		return nil
	})
	require.NoError(t, err)
	assert.True(t, called)
	band, err := fr.PriorityBandAccessor(10)
	require.NoError(t, err)
	assert.Same(t, &wantState, band.PolicyState())

	require.NoError(t, testutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(`
# HELP llm_d_epp_plugin_panics_total [ALPHA] Total number of plugin panics recovered, by extension point, plugin type and plugin name.
# TYPE llm_d_epp_plugin_panics_total counter
llm_d_epp_plugin_panics_total{extension_point="FairnessPolicy",plugin_name="boom",plugin_type="fair"} 2
`), "llm_d_epp_plugin_panics_total"))
}
