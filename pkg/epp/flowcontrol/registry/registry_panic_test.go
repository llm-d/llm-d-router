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
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	testclock "k8s.io/utils/clock/testing"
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

func TestFlowRegistry_FairnessNewStateDynamicPanicRetriesAfterBackoff(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	t.Cleanup(metrics.Reset)

	var (
		fr                *FlowRegistry
		shouldPanic       bool
		newStateCalls     int
		expectUnlocked    bool
		reconcileHeldLock bool
		retryUnlocked     bool
	)
	wantState := struct{ ready bool }{ready: true}
	defaults := newTestPriorityBandPolicyDefaults()
	cfg, err := NewConfig(defaults, WithDefaultPriorityBand(&PriorityBandConfig{
		FairnessPolicy: &fwkfcmocks.MockFairnessPolicy{
			TypedNameV: fwkplugin.TypedName{Type: "fair", Name: "boom"},
			NewStateFunc: func(context.Context) any {
				newStateCalls++
				if fr != nil {
					unlocked := fr.mu.TryLock()
					if unlocked {
						fr.mu.Unlock()
					}
					if expectUnlocked {
						retryUnlocked = unlocked
					} else {
						reconcileHeldLock = !unlocked
					}
				}
				if shouldPanic {
					panic("state boom")
				}
				return &wantState
			},
		},
	}))
	require.NoError(t, err)

	clk := testclock.NewFakeClock(time.Unix(100, 0))
	logs := &strings.Builder{}
	fr = NewFlowRegistry(cfg, logutil.NewTestLoggerWithWriter(logs), withClock(clk))
	newStateCalls = 0 // Ignore band 0 startup initialization.

	// Dynamic provisioning recovers, unlocks fr.mu, and does not publish a band with nil state.
	shouldPanic = true
	fr.ApplyDesiredPriorities(map[int]struct{}{10: {}})
	_, err = fr.PriorityBandAccessor(10)
	require.ErrorIs(t, err, contracts.ErrPriorityBandNotFound)
	assert.NotContains(t, fr.AllOrderedPriorityLevels(), 10)
	assert.Equal(t, 1, newStateCalls)
	assert.True(t, reconcileHeldLock, "control-plane reconcile holds fr.mu while calling provisionPriorityBandLocked")
	assert.Equal(t, 1, strings.Count(logs.String(), "Plugin panicked"))
	assert.Equal(t, 1, strings.Count(logs.String(), "Provisioning priority band from control plane"))

	// Repeated reconcile while panicking suppresses both the panic log and provisioning info log.
	fr.ApplyDesiredPriorities(map[int]struct{}{10: {}})
	assert.Equal(t, 2, newStateCalls)
	assert.Equal(t, 1, strings.Count(logs.String(), "Plugin panicked"))
	assert.Equal(t, 1, strings.Count(logs.String(), "Provisioning priority band from control plane"))

	// Removing and re-adding the band clears the tracked failure and logs the new failure once.
	fr.ApplyDesiredPriorities(map[int]struct{}{})
	fr.ApplyDesiredPriorities(map[int]struct{}{10: {}})
	assert.Equal(t, 3, newStateCalls)
	assert.Equal(t, 2, strings.Count(logs.String(), "Plugin panicked"))
	assert.Equal(t, 2, strings.Count(logs.String(), "Provisioning priority band from control plane"))

	// Requests within the backoff window return the cached panic error without re-calling NewState or logging.
	key := flowcontrol.FlowKey{ID: "flow-a", Priority: 10}
	called := false
	for range 10 {
		err = fr.WithConnection(key, func(contracts.ActiveFlowConnection) error {
			called = true
			return nil
		})
		require.Error(t, err)
		assert.False(t, called)
		assert.NotErrorIs(t, err, contracts.ErrPriorityBandNotFound)
		assert.ErrorContains(t, err, "FairnessPolicy plugin boom/fair panicked")
		assert.NotContains(t, err.Error(), "state boom")
	}
	assert.Equal(t, 3, newStateCalls)
	assert.Equal(t, 2, strings.Count(logs.String(), "Plugin panicked"))

	// Once backoff expires, the next request retries outside fr.mu without logging again.
	expectUnlocked = true
	retryUnlocked = false
	clk.Step(bandInitRetryInterval)
	err = fr.WithConnection(key, func(contracts.ActiveFlowConnection) error {
		called = true
		return nil
	})
	require.Error(t, err)
	assert.Equal(t, 4, newStateCalls)
	assert.True(t, retryUnlocked, "request-path retry must invoke NewState outside fr.mu")
	assert.Equal(t, 2, strings.Count(logs.String(), "Plugin panicked"))
	assert.Equal(t, 2, strings.Count(logs.String(), "Provisioning priority band from control plane"))

	// Once NewState recovers and backoff expires, the next request provisions the band outside fr.mu.
	shouldPanic = false
	retryUnlocked = false
	clk.Step(bandInitRetryInterval)
	err = fr.WithConnection(key, func(contracts.ActiveFlowConnection) error {
		called = true
		return nil
	})
	require.NoError(t, err)
	assert.True(t, called)
	assert.True(t, retryUnlocked, "request-path recovery must invoke NewState outside fr.mu")
	assert.Equal(t, 5, newStateCalls)
	band, err := fr.PriorityBandAccessor(10)
	require.NoError(t, err)
	assert.Same(t, &wantState, band.PolicyState())

	require.NoError(t, testutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(`
# HELP llm_d_epp_plugin_panics_total [ALPHA] Total number of plugin panics recovered, by extension point, plugin type and plugin name.
# TYPE llm_d_epp_plugin_panics_total counter
llm_d_epp_plugin_panics_total{extension_point="FairnessPolicy",plugin_name="boom",plugin_type="fair"} 4
`), "llm_d_epp_plugin_panics_total"))
}

func TestFlowRegistry_FairnessNewStateDynamicPanicConcurrentRetry(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	t.Cleanup(metrics.Reset)

	started := make(chan struct{})
	release := make(chan struct{})
	var (
		newStateCalls atomic.Int32
		blockRetry    atomic.Bool
		shouldPanic   atomic.Bool
	)
	defaults := newTestPriorityBandPolicyDefaults()
	cfg, err := NewConfig(defaults, WithDefaultPriorityBand(&PriorityBandConfig{
		FairnessPolicy: &fwkfcmocks.MockFairnessPolicy{
			TypedNameV: fwkplugin.TypedName{Type: "fair", Name: "boom"},
			NewStateFunc: func(context.Context) any {
				newStateCalls.Add(1)
				if blockRetry.CompareAndSwap(true, false) {
					close(started)
					<-release
				}
				if shouldPanic.Load() {
					panic("state boom")
				}
				return struct{}{}
			},
		},
	}))
	require.NoError(t, err)

	clk := testclock.NewFakeClock(time.Unix(100, 0))
	fr := NewFlowRegistry(cfg, logr.Discard(), withClock(clk))
	newStateCalls.Store(0)

	shouldPanic.Store(true)
	fr.ApplyDesiredPriorities(map[int]struct{}{10: {}})
	require.Equal(t, int32(1), newStateCalls.Load())

	clk.Step(bandInitRetryInterval)
	blockRetry.Store(true)
	key := flowcontrol.FlowKey{ID: "flow-a", Priority: 10}
	errCh := make(chan error, 1)
	go func() {
		errCh <- fr.WithConnection(key, func(contracts.ActiveFlowConnection) error { return nil })
	}()
	<-started

	// Use a second flow in the same band so WithConnection does not serialize on flow-a's initOnce.
	// Both the read-lock fast path and a racer entering retryDesiredBandProvisioning return the cached error.
	otherKey := flowcontrol.FlowKey{ID: "flow-b", Priority: 10}
	err = fr.WithConnection(otherKey, func(contracts.ActiveFlowConnection) error { return nil })
	require.ErrorContains(t, err, "FairnessPolicy plugin boom/fair panicked")
	_, _, err = fr.retryDesiredBandProvisioning(otherKey)
	require.ErrorContains(t, err, "FairnessPolicy plugin boom/fair panicked")
	assert.Equal(t, int32(2), newStateCalls.Load())

	close(release)
	require.ErrorContains(t, <-errCh, "FairnessPolicy plugin boom/fair panicked")
	assert.Equal(t, int32(2), newStateCalls.Load())
}
