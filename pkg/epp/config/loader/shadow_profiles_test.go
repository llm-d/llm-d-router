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
	"math"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
)

func TestLoadShadowProfilesValid(t *testing.T) {
	registerTestPlugins(t)

	const cfgYAML = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: scorer1
  type: test-scorer
- name: scorer2
  type: test-scorer
- name: picker1
  type: max-score-picker
- type: single-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: scorer1
    weight: 2
  - pluginRef: picker1
shadowProfiles:
- name: candidate-v2
  targetProfile: default
  sampleRate: 0.05
  headerTrigger: x-epp-shadow-profile
  plugins:
  - pluginRef: scorer2
    weight: 3
  - pluginRef: picker1
- name: candidate-defaults
  targetProfile: default
  plugins:
  - pluginRef: scorer1
`
	rawCfg, _, err := LoadRawConfig([]byte(cfgYAML), logr.Discard())
	require.NoError(t, err)
	require.Len(t, rawCfg.ShadowProfiles, 2)

	handle := fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithSchedulingProfileNames(SchedulingProfileNames(rawCfg)))
	cfg, err := InstantiateAndConfigure(rawCfg, handle, logr.Discard())
	require.NoError(t, err)
	require.NotNil(t, cfg.SchedulerConfig)

	// Defaults apply to shadow profiles without explicit weights or pickers.
	defaultsShadow := rawCfg.ShadowProfiles[1]
	require.Len(t, defaultsShadow.Plugins, 2)
	require.NotNil(t, defaultsShadow.Plugins[0].Weight)
	assert.Equal(t, DefaultScorerWeight, *defaultsShadow.Plugins[0].Weight)
	assert.Equal(t, "picker1", defaultsShadow.Plugins[1].PluginRef)

	// Scheduling runs primary + header-triggered shadow without altering primary selection.
	scheduler := scheduling.NewSchedulerWithConfig(cfg.SchedulerConfig)
	req := &fwksched.InferenceRequest{
		RequestID:   "req-1",
		TargetModel: "m1",
		Headers:     map[string]string{"x-epp-shadow-profile": "candidate-v2"},
	}
	endpoints := []fwksched.Endpoint{
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}}, &fwkdl.Metrics{}, nil),
	}
	res, err := scheduler.Schedule(t.Context(), req, endpoints)
	require.NoError(t, err)
	assert.Equal(t, "default", res.PrimaryProfileName)
	assert.Equal(t, "pod1", res.PrimaryEndpoint().GetMetadata().ID.Name)
}

func TestLoadShadowProfilesInvalid(t *testing.T) {
	registerTestPlugins(t)

	const basePlugins = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: scorer1
  type: test-scorer
- name: picker1
  type: test-picker
- name: picker2
  type: ` + maxscore.MaxScorePickerType + `
- name: parser1
  type: openai-parser
- type: single-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: scorer1
    weight: 1
  - pluginRef: picker1
`

	tests := []struct {
		name    string
		suffix  string
		wantErr string
	}{
		{
			name: "missing_name",
			suffix: `
shadowProfiles:
- targetProfile: default
  plugins:
  - pluginRef: scorer1
`,
			wantErr: "missing a name",
		},
		{
			name: "duplicate_shadow_name",
			suffix: `
shadowProfiles:
- name: cand
  targetProfile: default
  plugins:
  - pluginRef: scorer1
- name: cand
  targetProfile: default
  plugins:
  - pluginRef: scorer1
`,
			wantErr: "duplicate name 'cand'",
		},
		{
			name: "conflicts_with_primary_profile_name",
			suffix: `
shadowProfiles:
- name: default
  targetProfile: default
  plugins:
  - pluginRef: scorer1
`,
			wantErr: "conflicts with a primary scheduling profile",
		},
		{
			name: "missing_target_profile",
			suffix: `
shadowProfiles:
- name: cand
  plugins:
  - pluginRef: scorer1
`,
			wantErr: "missing a 'targetProfile'",
		},
		{
			name: "unknown_target_profile",
			suffix: `
shadowProfiles:
- name: cand
  targetProfile: nonexistent
  plugins:
  - pluginRef: scorer1
`,
			wantErr: "undefined targetProfile 'nonexistent'",
		},
		{
			name: "negative_sample_rate",
			suffix: `
shadowProfiles:
- name: cand
  targetProfile: default
  sampleRate: -0.1
  plugins:
  - pluginRef: scorer1
`,
			wantErr: "sampleRate must be in [0.0, 1.0]",
		},
		{
			name: "sample_rate_above_one",
			suffix: `
shadowProfiles:
- name: cand
  targetProfile: default
  sampleRate: 1.5
  plugins:
  - pluginRef: scorer1
`,
			wantErr: "sampleRate must be in [0.0, 1.0]",
		},
		{
			name: "empty_plugin_ref",
			suffix: `
shadowProfiles:
- name: cand
  targetProfile: default
  plugins:
  - pluginRef: ""
`,
			wantErr: "missing a 'pluginRef'",
		},
		{
			name: "undefined_plugin_ref",
			suffix: `
shadowProfiles:
- name: cand
  targetProfile: default
  plugins:
  - pluginRef: missing-plugin
`,
			wantErr: "references undefined plugin 'missing-plugin'",
		},
		{
			name: "duplicate_plugin_ref_in_shadow_profile",
			suffix: `
shadowProfiles:
- name: cand
  targetProfile: default
  plugins:
  - pluginRef: scorer1
  - pluginRef: scorer1
`,
			wantErr: "lists plugin 'scorer1' more than once",
		},
		{
			name: "multiple_pickers_in_shadow_profile",
			suffix: `
shadowProfiles:
- name: cand
  targetProfile: default
  plugins:
  - pluginRef: picker1
  - pluginRef: picker2
`,
			wantErr: "already have a registered picker",
		},
		{
			name: "non_scheduling_plugin_in_shadow_profile",
			suffix: `
shadowProfiles:
- name: cand
  targetProfile: default
  plugins:
  - pluginRef: parser1
`,
			wantErr: "must implement Filter, Scorer, or Picker",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rawCfg, _, err := LoadRawConfig([]byte(basePlugins+tc.suffix), logr.Discard())
			require.NoError(t, err)
			handle := fwkplugin.NewEppHandle(t.Context(), nil)
			_, err = InstantiateAndConfigure(rawCfg, handle, logr.Discard())
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.wantErr)
		})
	}
}

func TestValidateShadowProfilesNaNSampleRate(t *testing.T) {
	cfg := &configapiv1.EndpointPickerConfig{
		Plugins: []configapiv1.PluginSpec{{Name: "scorer1", Type: testScorerType}},
		SchedulingProfiles: []configapiv1.SchedulingProfile{
			{Name: "default", Plugins: []configapiv1.SchedulingPlugin{{PluginRef: "scorer1"}}},
		},
		ShadowProfiles: []configapiv1.ShadowProfile{
			{
				Name:          "cand",
				TargetProfile: "default",
				SampleRate:    math.NaN(),
				Plugins:       []configapiv1.SchedulingPlugin{{PluginRef: "scorer1"}},
			},
		},
	}

	err := validateShadowProfiles(cfg)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "sampleRate must be in [0.0, 1.0]")
}

type reloadCountingScorer struct {
	typedName fwkplugin.TypedName
	calls     atomic.Int64
}

func (s *reloadCountingScorer) TypedName() fwkplugin.TypedName    { return s.typedName }
func (s *reloadCountingScorer) Category() fwksched.ScorerCategory { return fwksched.Balance }
func (s *reloadCountingScorer) Score(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	s.calls.Add(1)
	scores := make(map[fwksched.Endpoint]float64, len(endpoints))
	for _, ep := range endpoints {
		scores[ep] = 1.0
	}
	return scores
}

func TestBuildSchedulerForReloadShadowProfiles(t *testing.T) {
	registerTestPlugins(t)

	const countingScorerType = "reload-shadow-counting-scorer"
	fwkplugin.Register(countingScorerType, fwkplugin.StabilityAlpha, func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &reloadCountingScorer{typedName: fwkplugin.TypedName{Type: countingScorerType, Name: name}}, nil
	})
	t.Cleanup(func() {
		delete(fwkplugin.Registry, countingScorerType)
		delete(fwkplugin.RegistryMetadata, countingScorerType)
	})

	const startupYAML = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: primary-scorer
  type: test-scorer
- name: shadow-scorer
  type: reload-shadow-counting-scorer
- name: picker1
  type: max-score-picker
- type: single-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: primary-scorer
    weight: 2
  - pluginRef: picker1
shadowProfiles:
- name: candidate-defaults
  targetProfile: default
  sampleRate: 1.0
  plugins:
  - pluginRef: shadow-scorer
`
	startup, _, err := LoadRawConfig([]byte(startupYAML), logr.Discard())
	require.NoError(t, err)
	startupSource := startup.DeepCopy()

	handle := fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithSchedulingProfileNames(SchedulingProfileNames(startup)))
	_, err = InstantiateAndConfigure(startup, handle, logr.Discard())
	require.NoError(t, err)

	shadowScorer, ok := handle.Plugin("shadow-scorer").(*reloadCountingScorer)
	require.True(t, ok)

	t.Run("scheduling_profile_reload_preserves_shadow_profiles", func(t *testing.T) {
		candidateYAML := strings.Replace(startupYAML, "weight: 2", "weight: 5", 1)
		reloaded, schedulerConfig, err := BuildSchedulerForReload([]byte(candidateYAML), startupSource, startup.SchedulingProfiles, handle)
		require.NoError(t, err)
		require.NotNil(t, reloaded)
		require.NotNil(t, schedulerConfig)
		assert.Contains(t, schedulerConfig.String(), "ShadowProfiles:")
		assert.Contains(t, schedulerConfig.String(), "candidate-defaults")
		assert.Contains(t, schedulerConfig.String(), "picker1")

		req := &fwksched.InferenceRequest{RequestID: "reload-req", TargetModel: "m1"}
		endpoints := []fwksched.Endpoint{
			fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}}, &fwkdl.Metrics{}, nil),
		}
		_, err = reloaded.Schedule(t.Context(), req, endpoints)
		require.NoError(t, err)
		assert.Equal(t, int64(1), shadowScorer.calls.Load())
	})

	t.Run("shadow_profile_change_rejected_as_unsupported_reload", func(t *testing.T) {
		candidateYAML := strings.Replace(startupYAML, "sampleRate: 1.0", "sampleRate: 0.5", 1)
		_, _, err := BuildSchedulerForReload([]byte(candidateYAML), startupSource, startup.SchedulingProfiles, handle)
		require.ErrorIs(t, err, ErrUnsupportedReload)
	})
}
