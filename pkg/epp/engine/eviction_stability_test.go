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

package engine

import (
	"context"
	"encoding/json"
	"maps"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/config"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	fccontroller "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/controller"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	evictfiltering "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/eviction/filtering"
	evictordering "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/eviction/ordering"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
)

const errAlphaFlagMissing = "has Alpha stability level, but command line flag --allow-experimental-plugins is not set"

const (
	evictionEnabledConfigYAML = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
- flowControl
flowControl:
  enableEviction: true
`
	evictionDisabledConfigYAML = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
- flowControl
flowControl:
  enableEviction: false
`
	evictionFlowControlGateOffYAML = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
- flowControl=false
flowControl:
  enableEviction: true
`
	evictionCollidingUserPluginYAML = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
- flowControl
plugins:
- name: sheddable-eviction-filter
  type: max-score-picker
- type: single-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: sheddable-eviction-filter
flowControl:
  enableEviction: true
`
)

type dummyEvictionTestPlugin struct {
	typedName fwkplugin.TypedName
}

func (p *dummyEvictionTestPlugin) TypedName() fwkplugin.TypedName {
	return p.typedName
}

type spyEvictionFilter struct {
	name        string
	acceptCalls int
}

func (f *spyEvictionFilter) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: evictfiltering.SheddableFilterType, Name: f.name}
}

func (f *spyEvictionFilter) Accept(item *fwkfc.EvictionItem) bool {
	f.acceptCalls++
	return item.Priority >= 0
}

type spyEvictionOrdering struct {
	name      string
	lessCalls int
}

func (o *spyEvictionOrdering) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: evictordering.PriorityThenTimeOrderingType, Name: o.name}
}

func (o *spyEvictionOrdering) Less(a, b *fwkfc.EvictionItem) bool {
	o.lessCalls++
	return a.Priority > b.Priority
}

func makeEvictionTestSchedulingResult() *fwksched.SchedulingResult {
	ep := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}, nil, nil)
	return &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{ep}},
		},
	}
}

func snapshotPluginRegistry(t *testing.T) {
	t.Helper()
	// Populate global registries before snapshotting so cleanup restores
	// initialized maps even when a test runs isolated under sync.OnceFunc.
	RegisterInTreePlugins()
	origRegistry := maps.Clone(fwkplugin.Registry)
	origMetadata := maps.Clone(fwkplugin.RegistryMetadata)
	t.Cleanup(func() {
		fwkplugin.Registry = origRegistry
		fwkplugin.RegistryMetadata = origMetadata
	})
}

func overrideEvictionPluginAlpha(t *testing.T, pluginType string) {
	t.Helper()
	snapshotPluginRegistry(t)
	meta, ok := fwkplugin.RegistryMetadata[pluginType]
	require.True(t, ok, "%s must be registered", pluginType)
	meta.Stability = fwkplugin.StabilityAlpha
	fwkplugin.RegistryMetadata[pluginType] = meta
}

func newEvictionPolicyHandle(t *testing.T) fwkplugin.Handle {
	t.Helper()
	handle := fwkplugin.NewEppHandle(t.Context(), nil)
	orderingPlugin, err := fwkplugin.Registry[evictordering.PriorityThenTimeOrderingType](
		evictordering.PriorityThenTimeOrderingType, fwkplugin.StrictDecoder(nil), handle)
	require.NoError(t, err)
	filterPlugin, err := fwkplugin.Registry[evictfiltering.SheddableFilterType](
		evictfiltering.SheddableFilterType, fwkplugin.StrictDecoder(nil), handle)
	require.NoError(t, err)
	handle.AddPlugin(evictordering.PriorityThenTimeOrderingType, orderingPlugin)
	handle.AddPlugin(evictfiltering.SheddableFilterType, filterPlugin)
	return handle
}

func loadAndInstantiateForTest(t *testing.T, configText string) (*Config, *config.Config, fwkplugin.Handle, datastore.Datastore) {
	t.Helper()
	ctx, cancel := context.WithCancel(t.Context())
	t.Cleanup(cancel)

	cfg := testConfig(func(c *Config) {
		c.ConfigText = configText
		c.PoolName = "eviction-test-pool"
		c.AllowExperimentalPlugins = false
		c.RefreshMetricsInterval = 50 * time.Millisecond
		c.MetricsStalenessThreshold = time.Second
	})
	loaded, err := LoadRawConfig(ctx, &cfg)
	require.NoError(t, err)

	dlRuntime := datalayer.NewRuntime(cfg.RefreshMetricsInterval)
	ds := datastore.NewDatastore(ctx, dlRuntime)
	eppConfig, handle, _, err := InstantiateConfig(ctx, loaded.RawConfig, ds, dlRuntime, cfg.RefreshMetricsInterval, nil, nil)
	require.NoError(t, err)
	return &cfg, eppConfig, handle, ds
}

func TestInstantiateConfig_EvictionPlugins(t *testing.T) {
	t.Run("registers_beta_plugins_when_eviction_enabled", func(t *testing.T) {
		_, _, handle, _ := loadAndInstantiateForTest(t, evictionEnabledConfigYAML)
		for _, pluginType := range []string{
			evictfiltering.SheddableFilterType,
			evictordering.PriorityThenTimeOrderingType,
		} {
			meta, ok := fwkplugin.RegistryMetadata[pluginType]
			require.True(t, ok, "%s must be registered", pluginType)
			require.Equal(t, fwkplugin.StabilityBeta, meta.Stability, pluginType)
			require.NotNil(t, handle.Plugin(pluginType), "%s must be on handle", pluginType)
		}
		require.NoError(t, fwkplugin.ValidatePluginStability(handle, false))
	})

	t.Run("skips_eviction_plugins_when_eviction_disabled", func(t *testing.T) {
		_, _, handle, _ := loadAndInstantiateForTest(t, evictionDisabledConfigYAML)
		require.Nil(t, handle.Plugin(evictfiltering.SheddableFilterType))
		require.Nil(t, handle.Plugin(evictordering.PriorityThenTimeOrderingType))
		require.NoError(t, fwkplugin.ValidatePluginStability(handle, false))
	})

	t.Run("skips_eviction_plugins_when_flow_control_gate_off", func(t *testing.T) {
		_, _, handle, _ := loadAndInstantiateForTest(t, evictionFlowControlGateOffYAML)
		require.Nil(t, handle.Plugin(evictfiltering.SheddableFilterType))
		require.Nil(t, handle.Plugin(evictordering.PriorityThenTimeOrderingType))
		require.NoError(t, fwkplugin.ValidatePluginStability(handle, false))
	})

	t.Run("preserves_colliding_user_plugin_name", func(t *testing.T) {
		_, _, handle, _ := loadAndInstantiateForTest(t, evictionCollidingUserPluginYAML)
		userPlugin := handle.Plugin(evictfiltering.SheddableFilterType)
		require.NotNil(t, userPlugin)
		require.Equal(t, maxscore.MaxScorePickerType, userPlugin.TypedName().Type)

		evictFilter := handle.Plugin(evictfiltering.SheddableFilterType + "-default-1")
		require.NotNil(t, evictFilter, "eviction filter must be registered under a collision-free name")
		require.Equal(t, evictfiltering.SheddableFilterType, evictFilter.TypedName().Type)
		evictOrdering := handle.Plugin(evictordering.PriorityThenTimeOrderingType)
		require.NotNil(t, evictOrdering)
		require.Equal(t, evictordering.PriorityThenTimeOrderingType, evictOrdering.TypedName().Type)
		require.NoError(t, fwkplugin.ValidatePluginStability(handle, false))
	})

	t.Run("rejects_alpha_override_without_experimental_flag", func(t *testing.T) {
		overrideEvictionPluginAlpha(t, evictfiltering.SheddableFilterType)
		_, _, handle, _ := loadAndInstantiateForTest(t, evictionEnabledConfigYAML)
		err := fwkplugin.ValidatePluginStability(handle, false)
		require.ErrorContains(t, err, errAlphaFlagMissing)
		require.NoError(t, fwkplugin.ValidatePluginStability(handle, true))
	})
}

func TestBuildRequestEvictor_AllowsDefaultBetaPlugins(t *testing.T) {
	snapshotPluginRegistry(t)

	t.Run("default_registry_without_experimental_flag", func(t *testing.T) {
		evictor, err := buildRequestEvictor(nil, false)
		require.NoError(t, err)
		require.NotNil(t, evictor)
	})

	t.Run("reuses_plugins_from_handle", func(t *testing.T) {
		handle := fwkplugin.NewEppHandle(t.Context(), nil)
		spyOrdering := &spyEvictionOrdering{name: "custom-eviction-ordering"}
		spyFilter := &spyEvictionFilter{name: "custom-eviction-filter"}
		handle.AddPlugin(spyOrdering.name, spyOrdering)
		handle.AddPlugin(spyFilter.name, spyFilter)

		evictor, err := buildRequestEvictor(handle, false)
		require.NoError(t, err)
		require.NotNil(t, evictor)

		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		res := makeEvictionTestSchedulingResult()
		require.NoError(t, evictor.PreRequest(ctx, &fwksched.InferenceRequest{
			RequestID:  "req-10",
			Objectives: fwksched.RequestObjectives{Priority: 10},
		}, res))
		require.NoError(t, evictor.PreRequest(ctx, &fwksched.InferenceRequest{
			RequestID:  "req-20",
			Objectives: fwksched.RequestObjectives{Priority: 20},
		}, res))

		_, evictable := evictor.Stats()
		require.Equal(t, 2, spyFilter.acceptCalls)
		require.Equal(t, 2, evictable)
		require.GreaterOrEqual(t, spyOrdering.lessCalls, 1)
		priority, ok := evictor.PeekVictimPriority()
		require.True(t, ok)
		require.Equal(t, 20, priority)
	})
}

func TestBuildRequestEvictor_RejectsDisallowedOrInvalid(t *testing.T) {
	t.Run("rejects_alpha_override_without_experimental_flag", func(t *testing.T) {
		overrideEvictionPluginAlpha(t, evictfiltering.SheddableFilterType)

		evictor, err := buildRequestEvictor(nil, false)
		require.Nil(t, evictor)
		require.ErrorContains(t, err, errAlphaFlagMissing)
	})

	t.Run("rejects_handle_alpha_override_without_experimental_flag", func(t *testing.T) {
		overrideEvictionPluginAlpha(t, evictordering.PriorityThenTimeOrderingType)
		handle := newEvictionPolicyHandle(t)

		evictor, err := buildRequestEvictor(handle, false)
		require.Nil(t, evictor)
		require.ErrorContains(t, err, errAlphaFlagMissing)
	})

	t.Run("fails_when_ordering_plugin_unregistered", func(t *testing.T) {
		snapshotPluginRegistry(t)
		delete(fwkplugin.Registry, evictordering.PriorityThenTimeOrderingType)
		delete(fwkplugin.RegistryMetadata, evictordering.PriorityThenTimeOrderingType)

		evictor, err := buildRequestEvictor(nil, false)
		require.Nil(t, evictor)
		require.ErrorContains(t, err, evictordering.PriorityThenTimeOrderingType)
		require.ErrorContains(t, err, "is not registered")
	})

	t.Run("fails_when_filter_plugin_unregistered", func(t *testing.T) {
		snapshotPluginRegistry(t)
		delete(fwkplugin.Registry, evictfiltering.SheddableFilterType)
		delete(fwkplugin.RegistryMetadata, evictfiltering.SheddableFilterType)

		evictor, err := buildRequestEvictor(nil, false)
		require.Nil(t, evictor)
		require.ErrorContains(t, err, evictfiltering.SheddableFilterType)
		require.ErrorContains(t, err, "is not registered")
	})

	t.Run("fails_when_handle_plugin_has_wrong_type", func(t *testing.T) {
		snapshotPluginRegistry(t)
		handle := fwkplugin.NewEppHandle(t.Context(), nil)
		handle.AddPlugin(evictordering.PriorityThenTimeOrderingType, &dummyEvictionTestPlugin{
			typedName: fwkplugin.TypedName{
				Type: evictordering.PriorityThenTimeOrderingType,
				Name: evictordering.PriorityThenTimeOrderingType,
			},
		})

		evictor, err := buildRequestEvictor(handle, false)
		require.Nil(t, evictor)
		require.ErrorContains(t, err, "does not implement")
		require.ErrorContains(t, err, "flowcontrol.EvictionOrderingPolicy")
		require.NotContains(t, err.Error(), "<nil>")
	})

	t.Run("fails_safely_when_factory_returns_nil", func(t *testing.T) {
		snapshotPluginRegistry(t)
		fwkplugin.Register(evictordering.PriorityThenTimeOrderingType, fwkplugin.StabilityBeta,
			func(string, *json.Decoder, fwkplugin.Handle) (fwkplugin.Plugin, error) {
				return nil, nil //nolint:nilnil // exercise defensive nil-factory handling
			})

		evictor, err := buildRequestEvictor(nil, false)
		require.Nil(t, evictor)
		require.ErrorContains(t, err, evictordering.PriorityThenTimeOrderingType)
		require.ErrorContains(t, err, "does not implement")
		require.ErrorContains(t, err, "flowcontrol.EvictionOrderingPolicy")

		handle := fwkplugin.NewEppHandle(t.Context(), nil)
		cfg := &config.Config{
			FlowControlConfig: &flowcontrol.Config{
				Controller: &fccontroller.Config{EnableEviction: true},
			},
		}
		err = ensureEvictionPlugins(handle, cfg)
		require.ErrorContains(t, err, evictordering.PriorityThenTimeOrderingType)
		require.ErrorContains(t, err, "does not implement")
		require.ErrorContains(t, err, "flowcontrol.EvictionOrderingPolicy")
	})
}

func TestInitAdmissionControl_EvictionStabilityGate(t *testing.T) {
	t.Run("fails_closed_for_alpha_override_without_experimental_flag", func(t *testing.T) {
		overrideEvictionPluginAlpha(t, evictfiltering.SheddableFilterType)
		cfg, eppConfig, handle, ds := loadAndInstantiateForTest(t, evictionEnabledConfigYAML)
		candidates := contracts.EndpointCandidates(requestcontrol.NewDatastoreEndpointCandidates(ds))
		_, _, requestEvictor, _, err := initAdmissionControl(
			t.Context(), cfg.RefreshMetricsInterval, cfg.MetricsStalenessThreshold, cfg.RequestBodyMemoryLimit,
			eppConfig, handle, cfg.AllowExperimentalPlugins, candidates, cfg.PoolName, "", logr.Discard())
		require.Nil(t, requestEvictor)
		require.ErrorContains(t, err, errAlphaFlagMissing)
	})

	successCases := []struct {
		name           string
		configText     string
		wantEvictor    bool
		wantController requestcontrol.AdmissionController
	}{
		{
			name:           "wires_evictor_without_experimental_flag",
			configText:     evictionEnabledConfigYAML,
			wantEvictor:    true,
			wantController: &requestcontrol.FlowControlAdmissionController{},
		},
		{
			name:           "skips_evictor_when_flow_control_gate_disabled",
			configText:     evictionFlowControlGateOffYAML,
			wantEvictor:    false,
			wantController: &requestcontrol.LegacyAdmissionController{},
		},
		{
			name:           "skips_evictor_when_eviction_disabled",
			configText:     evictionDisabledConfigYAML,
			wantEvictor:    false,
			wantController: &requestcontrol.FlowControlAdmissionController{},
		},
	}

	for _, tc := range successCases {
		t.Run(tc.name, func(t *testing.T) {
			cfg, eppConfig, handle, ds := loadAndInstantiateForTest(t, tc.configText)
			candidates := contracts.EndpointCandidates(requestcontrol.NewDatastoreEndpointCandidates(ds))
			admissionController, _, requestEvictor, _, err := initAdmissionControl(
				t.Context(), cfg.RefreshMetricsInterval, cfg.MetricsStalenessThreshold, cfg.RequestBodyMemoryLimit,
				eppConfig, handle, cfg.AllowExperimentalPlugins, candidates, cfg.PoolName, "", logr.Discard())
			require.NoError(t, err)
			require.IsType(t, tc.wantController, admissionController)
			if tc.wantEvictor {
				require.NotNil(t, requestEvictor)
			} else {
				require.Nil(t, requestEvictor)
			}
		})
	}
}

func TestEngineNew_EvictionStabilityGate(t *testing.T) {
	t.Run("allows_without_experimental_flag", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()

		eng, err := New(ctx, testConfig(func(c *Config) {
			c.ConfigText = evictionEnabledConfigYAML
			c.PoolName = "eviction-test-pool"
			c.AllowExperimentalPlugins = false
			c.RefreshMetricsInterval = 50 * time.Millisecond
			c.MetricsStalenessThreshold = time.Second
		}), WithLogger(logr.Discard()))
		require.NoError(t, err)
		require.NotNil(t, eng)
	})

	t.Run("colliding_user_plugin_name_allows_without_flag", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()

		eng, err := New(ctx, testConfig(func(c *Config) {
			c.ConfigText = evictionCollidingUserPluginYAML
			c.PoolName = "eviction-test-pool"
			c.AllowExperimentalPlugins = false
			c.RefreshMetricsInterval = 50 * time.Millisecond
			c.MetricsStalenessThreshold = time.Second
		}), WithLogger(logr.Discard()))
		require.NoError(t, err)
		require.NotNil(t, eng)
		userPlugin := eng.PluginHandle().Plugin(evictfiltering.SheddableFilterType)
		require.NotNil(t, userPlugin)
		require.Equal(t, maxscore.MaxScorePickerType, userPlugin.TypedName().Type)
		evictFilter := eng.PluginHandle().Plugin(evictfiltering.SheddableFilterType + "-default-1")
		require.NotNil(t, evictFilter, "eviction filter must be registered under a collision-free name")
		require.Equal(t, evictfiltering.SheddableFilterType, evictFilter.TypedName().Type)
	})

	t.Run("fails_closed_for_alpha_override_without_experimental_flag", func(t *testing.T) {
		overrideEvictionPluginAlpha(t, evictfiltering.SheddableFilterType)
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()

		eng, err := New(ctx, testConfig(func(c *Config) {
			c.ConfigText = evictionEnabledConfigYAML
			c.PoolName = "eviction-test-pool"
			c.AllowExperimentalPlugins = false
			c.RefreshMetricsInterval = 50 * time.Millisecond
			c.MetricsStalenessThreshold = time.Second
		}), WithLogger(logr.Discard()))
		require.Nil(t, eng)
		require.ErrorContains(t, err, errAlphaFlagMissing)

		eng, err = New(ctx, testConfig(func(c *Config) {
			c.ConfigText = evictionEnabledConfigYAML
			c.PoolName = "eviction-test-pool"
			c.AllowExperimentalPlugins = true
			c.RefreshMetricsInterval = 50 * time.Millisecond
			c.MetricsStalenessThreshold = time.Second
		}), WithLogger(logr.Discard()))
		require.NoError(t, err)
		require.NotNil(t, eng)
	})

	t.Run("colliding_user_plugin_name_rejects_alpha_override_without_flag", func(t *testing.T) {
		overrideEvictionPluginAlpha(t, evictfiltering.SheddableFilterType)
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()

		eng, err := New(ctx, testConfig(func(c *Config) {
			c.ConfigText = evictionCollidingUserPluginYAML
			c.PoolName = "eviction-test-pool"
			c.AllowExperimentalPlugins = false
			c.RefreshMetricsInterval = 50 * time.Millisecond
			c.MetricsStalenessThreshold = time.Second
		}), WithLogger(logr.Discard()))
		require.Nil(t, eng)
		require.ErrorContains(t, err, errAlphaFlagMissing)
		require.NotContains(t, err.Error(), "does not implement")
	})
}
