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

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/controller"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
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
		require.True(t, r.featureGates[controller.HAPopulateNonLeaderDatastoreFeatureGate])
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
		require.False(t, r.featureGates[controller.HAPopulateNonLeaderDatastoreFeatureGate])
	})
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
