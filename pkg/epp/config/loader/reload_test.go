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
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/single"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

func reloadStartup(t *testing.T, text string) (*configapiv1.EndpointPickerConfig, []configapiv1.SchedulingProfile, fwkplugin.Handle) {
	t.Helper()
	logger := logging.NewTestLogger()
	startup, _, err := LoadRawConfig([]byte(text), logger)
	require.NoError(t, err)
	source := startup.DeepCopy()
	handle := testutils.NewTestHandle(context.Background())
	_, err = InstantiateAndConfigure(startup, handle, logger)
	require.NoError(t, err)
	return source, startup.SchedulingProfiles, handle
}

func TestBuildReload(t *testing.T) {
	registerTestPlugins(t)
	RegisterFeatureGate(testFeatureGate, true)
	RegisterFeatureGate(flowcontrol.FeatureGate, false)

	startupSource, startupProfiles, handle := reloadStartup(t, successSchedulerConfigText)

	t.Run("profile change", func(t *testing.T) {
		candidate := strings.Replace(successSchedulerConfigText, "weight: 50", "weight: 25", 1)
		reload, err := BuildReload([]byte(candidate), startupSource, startupProfiles, handle)
		require.NoError(t, err)
		require.NotNil(t, reload.Scheduler)
		require.NotNil(t, reload.SchedulerConfig)
	})

	t.Run("static change", func(t *testing.T) {
		candidate := strings.Replace(successSchedulerConfigText, "blockSize: 32", "blockSize: 64", 1)
		_, err := BuildReload([]byte(candidate), startupSource, startupProfiles, handle)
		require.ErrorIs(t, err, ErrUnsupportedReload)
	})

	t.Run("profile rename", func(t *testing.T) {
		candidate := strings.Replace(successSchedulerConfigText, "name: default", "name: renamed", 1)
		_, err := BuildReload([]byte(candidate), startupSource, startupProfiles, handle)
		require.ErrorIs(t, err, ErrUnsupportedReload)
	})

	t.Run("explicit profile removed", func(t *testing.T) {
		candidate := strings.Replace(successSchedulerConfigText, "schedulingProfiles:\n- name: default\n  plugins:\n  - pluginRef: testScorer\n    weight: 50\n  - pluginRef: maxScorePicker\n", "", 1)
		require.NotEqual(t, successSchedulerConfigText, candidate)
		_, err := BuildReload([]byte(candidate), startupSource, startupProfiles, handle)
		require.ErrorIs(t, err, ErrUnsupportedReload)
	})

	t.Run("duplicate profile name", func(t *testing.T) {
		candidate := strings.Replace(successSchedulerConfigText, "dataLayer:\n", "- name: default\n  plugins:\n  - pluginRef: maxScorePicker\ndataLayer:\n", 1)
		_, err := BuildReload([]byte(candidate), startupSource, startupProfiles, handle)
		require.ErrorContains(t, err, "duplicate name")
	})

	t.Run("duplicate pluginRef in profile", func(t *testing.T) {
		candidate := strings.Replace(successSchedulerConfigText, "  - pluginRef: maxScorePicker\n", "  - pluginRef: testScorer\n    weight: 1\n  - pluginRef: maxScorePicker\n", 1)
		require.NotEqual(t, successSchedulerConfigText, candidate)
		_, err := BuildReload([]byte(candidate), startupSource, startupProfiles, handle)
		require.ErrorContains(t, err, "lists plugin 'testScorer' more than once")
	})

	t.Run("large static integer change", func(t *testing.T) {
		startupText := strings.Replace(successSchedulerConfigText, "blockSize: 32", "blockSize: 9007199254740992", 1)
		largeSource, largeProfiles, largeHandle := reloadStartup(t, startupText)

		candidate := strings.Replace(startupText, "blockSize: 9007199254740992", "blockSize: 9007199254740993", 1)
		_, err := BuildReload([]byte(candidate), largeSource, largeProfiles, largeHandle)
		require.ErrorIs(t, err, ErrUnsupportedReload)
	})

	t.Run("empty file", func(t *testing.T) {
		_, err := BuildReload(nil, startupSource, startupProfiles, handle)
		require.Error(t, err)
		require.NotErrorIs(t, err, ErrUnsupportedReload)
	})

	t.Run("startup non-scorer weight", func(t *testing.T) {
		startupText := strings.Replace(successSchedulerConfigText, "  - pluginRef: maxScorePicker\n", "  - pluginRef: maxScorePicker\n    weight: 2\n", 1)
		require.NotEqual(t, successSchedulerConfigText, startupText)
		weightedSource, weightedProfiles, weightedHandle := reloadStartup(t, startupText)

		_, err := BuildReload([]byte(startupText), weightedSource, weightedProfiles, weightedHandle)
		require.NoError(t, err)
	})
}

func TestBuildReloadRetainsSaturationFilter(t *testing.T) {
	registerTestPlugins(t)
	RegisterFeatureGate(testFeatureGate, true)
	RegisterFeatureGate(flowcontrol.FeatureGate, false)

	const detectorType = "test-saturation-filter"
	fwkplugin.Register(detectorType, fwkplugin.StabilityStable, func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &mockSaturationFilter{mockSaturationDetector{mockPlugin{t: fwkplugin.TypedName{Name: name, Type: detectorType}}}}, nil
	})

	startupText := strings.Replace(successSchedulerConfigText, "schedulingProfiles:\n",
		"- name: utilization-detector\n  type: test-saturation-filter\nschedulingProfiles:\n", 1)
	startupSource, startupProfiles, handle := reloadStartup(t, startupText)
	require.Equal(t, "utilization-detector", startupProfiles[0].Plugins[len(startupProfiles[0].Plugins)-1].PluginRef)

	candidate := strings.Replace(startupText, "weight: 50", "weight: 25", 1)
	require.NotEqual(t, startupText, candidate)
	reload, err := BuildReload([]byte(candidate), startupSource, startupProfiles, handle)
	require.NoError(t, err)
	scheduler := reload.Scheduler

	endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, nil, nil)
	_, err = scheduler.Schedule(context.Background(), &fwksched.InferenceRequest{}, []fwksched.Endpoint{endpoint})
	var typedErr errcommon.Error
	require.True(t, errors.As(err, &typedErr), "error is not an errcommon.Error: %v", err)
	require.Equal(t, errcommon.ResourceExhausted, typedErr.Code)
	require.Equal(t, string(errcommon.RequestDroppedReasonSaturated), typedErr.Headers[errcommon.RequestDroppedReasonHeaderKey])
}

func TestApplySchedulingDefaultsForReloadKeepsImplicitProfileOrder(t *testing.T) {
	handle := testutils.NewTestHandle(context.Background())
	for _, name := range []string{"scorer-a", "scorer-b", "scorer-c"} {
		handle.AddPlugin(name, &mockScorer{mockPlugin{t: fwkplugin.TypedName{Name: name, Type: testScorerType}}})
	}
	handle.AddPlugin("picker", &mockPicker{mockPlugin{t: fwkplugin.TypedName{Name: "picker", Type: testPickerType}}})
	handle.AddPlugin("handler", single.NewSingleProfileHandler())
	weight := DefaultScorerWeight
	startupProfiles := []configapiv1.SchedulingProfile{{
		Name: "default",
		Plugins: []configapiv1.SchedulingPlugin{
			{PluginRef: "scorer-a", Weight: &weight},
			{PluginRef: "scorer-b", Weight: &weight},
			{PluginRef: "scorer-c", Weight: &weight},
			{PluginRef: "picker"},
		},
	}}

	for range 32 {
		candidate := &configapiv1.EndpointPickerConfig{}
		require.NoError(t, applySchedulingDefaultsForReload(candidate, startupProfiles, handle))
		require.Equal(t, startupProfiles, candidate.SchedulingProfiles)
	}
}

func TestApplySchedulingDefaultsForReloadRestoresDefaultPicker(t *testing.T) {
	handle := testutils.NewTestHandle(context.Background())
	handle.AddPlugin("picker-a", &mockPicker{mockPlugin{t: fwkplugin.TypedName{Name: "picker-a", Type: testPickerType}}})
	handle.AddPlugin("picker-b", &mockPicker{mockPlugin{t: fwkplugin.TypedName{Name: "picker-b", Type: maxscore.MaxScorePickerType}}})
	handle.AddPlugin("handler", single.NewSingleProfileHandler())
	startupProfiles := []configapiv1.SchedulingProfile{{
		Name: "default", Plugins: []configapiv1.SchedulingPlugin{{PluginRef: "picker-a"}},
	}}

	candidate := &configapiv1.EndpointPickerConfig{
		Plugins: []configapiv1.PluginSpec{
			{Name: "picker-a", Type: testPickerType},
			{Name: "picker-b", Type: maxscore.MaxScorePickerType},
		},
		SchedulingProfiles: []configapiv1.SchedulingProfile{{Name: "default"}},
	}
	require.NoError(t, applySchedulingDefaultsForReload(candidate, startupProfiles, handle))
	require.Equal(t, []configapiv1.SchedulingPlugin{{PluginRef: "picker-b"}}, candidate.SchedulingProfiles[0].Plugins)

	candidate.SchedulingProfiles = []configapiv1.SchedulingProfile{{
		Name: "default", Plugins: []configapiv1.SchedulingPlugin{{PluginRef: "picker-a"}},
	}}
	require.NoError(t, applySchedulingDefaultsForReload(candidate, startupProfiles, handle))
	require.Equal(t, []configapiv1.SchedulingPlugin{{PluginRef: "picker-a"}}, candidate.SchedulingProfiles[0].Plugins)
}

func TestApplySchedulingDefaultsForReloadReusesInjectedPicker(t *testing.T) {
	handle := testutils.NewTestHandle(context.Background())
	const picker = maxscore.MaxScorePickerType
	handle.AddPlugin(picker, &mockPicker{mockPlugin{t: fwkplugin.TypedName{Name: picker, Type: picker}}})
	handle.AddPlugin("handler", single.NewSingleProfileHandler())
	candidate := &configapiv1.EndpointPickerConfig{SchedulingProfiles: []configapiv1.SchedulingProfile{{Name: "default"}}}

	require.NoError(t, applySchedulingDefaultsForReload(candidate, nil, handle))
	require.Equal(t, []configapiv1.SchedulingPlugin{{PluginRef: picker}}, candidate.SchedulingProfiles[0].Plugins)
	require.Empty(t, candidate.Plugins)
}

const testReconfigurableType = "test-reconfigurable"

// mockReconfigurable accepts any "level" and refuses a change of "fixed".
type mockReconfigurable struct {
	mockPlugin
	fixed   string
	level   int
	applied int
}

type mockReconfigurableParams struct {
	Fixed string `json:"fixed"`
	Level int    `json:"level"`
}

func (m *mockReconfigurable) PrepareReconfigure(parameters *json.Decoder) (func(), error) {
	var p mockReconfigurableParams
	if err := parameters.Decode(&p); err != nil {
		return nil, err
	}
	if p.Level < 0 {
		return nil, errors.New("level must not be negative")
	}
	if p.Fixed != m.fixed {
		return nil, fmt.Errorf("fixed: %w", fwkplugin.ErrStartupOnlyParameter)
	}
	return func() { m.level = p.Level; m.applied++ }, nil
}

func TestBuildReloadReconfigurablePlugin(t *testing.T) {
	registerTestPlugins(t)
	RegisterFeatureGate(testFeatureGate, true)
	RegisterFeatureGate(flowcontrol.FeatureGate, false)
	var instance *mockReconfigurable
	fwkplugin.Register(testReconfigurableType, fwkplugin.StabilityStable, func(name string, params *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		var p mockReconfigurableParams
		if err := params.Decode(&p); err != nil {
			return nil, err
		}
		instance = &mockReconfigurable{mockPlugin: mockPlugin{t: fwkplugin.TypedName{Name: name, Type: testReconfigurableType}}, fixed: p.Fixed, level: p.Level}
		return instance, nil
	})
	startupText := strings.Replace(successSchedulerConfigText, "schedulingProfiles:\n",
		"- name: knob\n  type: test-reconfigurable\n  parameters:\n    fixed: a\n    level: 1\nschedulingProfiles:\n", 1)
	startupSource, startupProfiles, handle := reloadStartup(t, startupText)
	require.Equal(t, 1, instance.level)

	t.Run("parameter_change_applies_only_on_apply", func(t *testing.T) {
		reload, err := BuildReload([]byte(strings.Replace(startupText, "level: 1", "level: 5", 1)), startupSource, startupProfiles, handle)
		require.NoError(t, err)
		require.Equal(t, 1, instance.level, "BuildReload must not change the plugin")
		reload.Apply()
		require.Equal(t, 5, instance.level)
	})

	t.Run("plugin_refuses_a_startup_only_parameter", func(t *testing.T) {
		_, err := BuildReload([]byte(strings.Replace(startupText, "fixed: a", "fixed: b", 1)), startupSource, startupProfiles, handle)
		require.ErrorIs(t, err, ErrUnsupportedReload)
		require.ErrorIs(t, err, fwkplugin.ErrStartupOnlyParameter)
	})

	t.Run("invalid_parameters_are_rejected_not_unsupported", func(t *testing.T) {
		_, err := BuildReload([]byte(strings.Replace(startupText, "level: 1", "level: -1", 1)), startupSource, startupProfiles, handle)
		require.Error(t, err)
		require.NotErrorIs(t, err, ErrUnsupportedReload)
	})

	t.Run("unknown_parameter_is_rejected", func(t *testing.T) {
		_, err := BuildReload([]byte(strings.Replace(startupText, "level: 1", "level: 1\n    typo: 1", 1)), startupSource, startupProfiles, handle)
		require.ErrorContains(t, err, "unknown field")
		require.NotErrorIs(t, err, ErrUnsupportedReload)
	})

	t.Run("a_rejected_reload_applies_nothing", func(t *testing.T) {
		before := instance.applied
		candidate := strings.Replace(startupText, "level: 1", "level: 9", 1)
		candidate = strings.Replace(candidate, "name: default", "name: renamed", 1)
		_, err := BuildReload([]byte(candidate), startupSource, startupProfiles, handle)
		require.ErrorIs(t, err, ErrUnsupportedReload)
		require.Equal(t, before, instance.applied)
	})

	t.Run("other_plugins_stay_startup_only", func(t *testing.T) {
		candidate := strings.Replace(startupText, "level: 1", "level: 2", 1)
		candidate = strings.Replace(candidate, "blockSize: 32", "blockSize: 64", 1)
		_, err := BuildReload([]byte(candidate), startupSource, startupProfiles, handle)
		require.ErrorIs(t, err, ErrUnsupportedReload)
	})
}

const testRebuildableType = "test-rebuildable"

// mockRebuildable keeps the endpoint that its parameters name, and declares the
// data dependencies that they list.
type mockRebuildable struct {
	mockPlugin
	mockRebuildableParams
}

type mockRebuildableParams struct {
	Endpoint string `json:"endpoint"`
	Requires string `json:"requires"`
	Reads    string `json:"reads"`
	Writes   string `json:"writes"`
}

func (m *mockRebuildable) Filter(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	return slices.DeleteFunc(slices.Clone(endpoints), func(endpoint fwksched.Endpoint) bool {
		return endpoint.GetMetadata().ID.Name != m.Endpoint
	})
}

func (m *mockRebuildable) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{
		Required: map[fwkplugin.DataKey]any{fwkplugin.NewDataKey("required", m.Requires): nil},
		Optional: map[fwkplugin.DataKey]any{fwkplugin.NewDataKey("optional", m.Reads): nil},
	}
}

func (m *mockRebuildable) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{fwkplugin.NewDataKey("produced", m.Writes): nil}
}

const rebuildableConfigText = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: in-profile
  type: test-rebuildable
  parameters:
    endpoint: endpoint-a
- name: referenced
  type: test-rebuildable
  parameters:
    endpoint: endpoint-c
- type: test-referencing
  parameters:
    dependency: referenced
- type: max-score-picker
- type: single-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: in-profile
  - pluginRef: max-score-picker
`

func TestBuildReloadRebuildablePlugin(t *testing.T) {
	registerTestPlugins(t)
	RegisterFeatureGate(testFeatureGate, true)
	RegisterFeatureGate(flowcontrol.FeatureGate, false)
	built := 0
	fwkplugin.RegisterRebuildable(testRebuildableType, fwkplugin.StabilityStable, func(name string, params *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		plugin := &mockRebuildable{mockPlugin: mockPlugin{t: fwkplugin.TypedName{Name: name, Type: testRebuildableType}}}
		if err := params.Decode(&plugin.mockRebuildableParams); err != nil {
			return nil, err
		}
		built++
		return plugin, nil
	})
	fwkplugin.RegisterWithPluginDependencies("test-referencing", fwkplugin.StabilityStable, func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &mockPlugin{t: fwkplugin.TypedName{Name: name, Type: "test-referencing"}}, nil
	}, mockWithDependenciesConfigParser)
	startupSource, startupProfiles, handle := reloadStartup(t, rebuildableConfigText)
	startupInstance := handle.Plugin("in-profile").(*mockRebuildable)

	t.Run("changed_parameters_route_through_a_new_instance", func(t *testing.T) {
		candidate := strings.Replace(rebuildableConfigText, "endpoint: endpoint-a", "endpoint: endpoint-b", 1)
		reload, err := BuildReload([]byte(candidate), startupSource, startupProfiles, handle)
		require.NoError(t, err)
		require.Equal(t, "endpoint-b", scheduledEndpoint(t, reload.Scheduler))
		require.Equal(t, "endpoint-a", startupInstance.Endpoint, "the running scheduler keeps its instance")
	})

	t.Run("unchanged_parameters_keep_the_startup_instance", func(t *testing.T) {
		before := built
		reload, err := BuildReload([]byte(rebuildableConfigText), startupSource, startupProfiles, handle)
		require.NoError(t, err)
		require.Equal(t, "endpoint-a", scheduledEndpoint(t, reload.Scheduler))
		require.Equal(t, before, built)
	})

	t.Run("instance_stays_until_its_parameters_change_again", func(t *testing.T) {
		candidate := strings.Replace(rebuildableConfigText, "endpoint: endpoint-a", "endpoint: endpoint-b", 1)
		first, err := BuildReload([]byte(candidate), startupSource, startupProfiles, handle)
		require.NoError(t, err)

		unrelated, err := BuildReload([]byte(candidate), startupSource, startupProfiles, first.Handle)
		require.NoError(t, err)
		require.Same(t, first.Handle.Plugin("in-profile"), unrelated.Handle.Plugin("in-profile"))
		require.Equal(t, "endpoint-b", scheduledEndpoint(t, unrelated.Scheduler))

		reverted, err := BuildReload([]byte(rebuildableConfigText), startupSource, startupProfiles, unrelated.Handle)
		require.NoError(t, err)
		require.Equal(t, "endpoint-a", scheduledEndpoint(t, reverted.Scheduler))
	})

	for _, tt := range []struct {
		name     string
		old, new string
	}{
		{name: "other_required_data", old: "endpoint: endpoint-a", new: "endpoint: endpoint-a\n    requires: other"},
		{name: "other_optional_data", old: "endpoint: endpoint-a", new: "endpoint: endpoint-a\n    reads: other"},
		{name: "other_produced_data", old: "endpoint: endpoint-a", new: "endpoint: endpoint-a\n    writes: other"},
		{name: "instance_held_by_another_plugin", old: "endpoint: endpoint-c", new: "endpoint: endpoint-b"},
	} {
		t.Run(tt.name+"_is_unsupported", func(t *testing.T) {
			candidate := strings.Replace(rebuildableConfigText, tt.old, tt.new, 1)
			_, err := BuildReload([]byte(candidate), startupSource, startupProfiles, handle)
			require.ErrorIs(t, err, ErrUnsupportedReload)
		})
	}

	t.Run("invalid_parameters_are_rejected_not_unsupported", func(t *testing.T) {
		candidate := strings.Replace(rebuildableConfigText, "endpoint: endpoint-a", "typo: endpoint-b", 1)
		_, err := BuildReload([]byte(candidate), startupSource, startupProfiles, handle)
		require.ErrorContains(t, err, "unknown field")
		require.NotErrorIs(t, err, ErrUnsupportedReload)
	})
}

// scheduledEndpoint returns the name of the endpoint that scheduler picks out of
// endpoint-a, endpoint-b, and endpoint-c.
func scheduledEndpoint(t *testing.T, scheduler *scheduling.Scheduler) string {
	t.Helper()
	endpoints := make([]fwksched.Endpoint, 3)
	for i, name := range []string{"endpoint-a", "endpoint-b", "endpoint-c"} {
		endpoints[i] = fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Name: name}},
			&fwkdl.Metrics{UpdateTime: time.Now()}, nil)
	}
	result, err := scheduler.Schedule(t.Context(), &fwksched.InferenceRequest{}, endpoints)
	require.NoError(t, err)
	return result.ProfileResults[result.PrimaryProfileName].FirstEndpoint().GetMetadata().ID.Name
}
