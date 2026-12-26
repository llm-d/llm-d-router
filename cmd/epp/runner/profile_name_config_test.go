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

package runner

import (
	"context"
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

// TestSessionAffinityProfileNameConfigLoad verifies the production config path
// passes the configured scheduling profile names to plugin factories, including
// the implicit "default" profile when the config defines none.
func TestSessionAffinityProfileNameConfigLoad(t *testing.T) {
	const withProfiles = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: session-affinity-filter
  name: affinity
  parameters:
    profileName: %s
- type: max-score-picker
- type: single-profile-handler
schedulingProfiles:
- name: prefill
  plugins:
  - pluginRef: affinity
  - pluginRef: max-score-picker
`
	const withoutProfiles = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: session-affinity-filter
  name: affinity
  parameters:
    profileName: %s
`
	tests := []struct {
		name    string
		config  string
		profile string
		wantErr string
	}{
		{name: "defined profile", config: withProfiles, profile: "prefill"},
		{name: "undefined profile", config: withProfiles, profile: "prefil", wantErr: "scheduling profile 'prefil' is not defined"},
		{name: "implicit default profile", config: withoutProfiles, profile: "default"},
		{name: "undefined profile without schedulingProfiles", config: withoutProfiles, profile: "prefill", wantErr: "scheduling profile 'prefill' is not defined"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			opts := runserver.NewOptions()
			opts.ConfigText = fmt.Sprintf(tt.config, tt.profile)
			opts.PoolName = "profile-name-test-pool"

			r := NewRunner()
			rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
			require.NoError(t, err)

			ds := datastore.NewDatastore(ctx, r.setupMetricsCollection(opts))
			_, err = r.parseConfigurationPhaseTwo(ctx, rawConfig, ds, opts.RefreshMetricsInterval)
			if tt.wantErr != "" {
				require.ErrorContains(t, err, tt.wantErr)
				return
			}
			require.NoError(t, err)
		})
	}
}

func TestPluginProfileNameConfigLoad(t *testing.T) {
	const config = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: %s
  parameters:
    %s: %s
- type: max-score-picker
schedulingProfiles:
- name: prefill
  plugins:
  - pluginRef: max-score-picker
`
	tests := []struct {
		name       string
		pluginType string
		param      string
		profile    string
		wantErr    string
	}{
		{name: "topology_stamp_profile_name_defined", pluginType: "topology-stamp-handler", param: "profileName", profile: "prefill"},
		{name: "topology_stamp_profile_name_undefined", pluginType: "topology-stamp-handler", param: "profileName", profile: "prefil", wantErr: "scheduling profile 'prefil' is not defined"},
		{name: "header_profile_default_profile_defined", pluginType: "header-profile-handler", param: "defaultProfile", profile: "prefill"},
		{name: "header_profile_default_profile_undefined", pluginType: "header-profile-handler", param: "defaultProfile", profile: "prefil", wantErr: "scheduling profile 'prefil' is not defined"},
		{name: "header_profile_prefill_profile_defined", pluginType: "header-profile-handler", param: "prefillProfile", profile: "prefill"},
		{name: "header_profile_prefill_profile_undefined", pluginType: "header-profile-handler", param: "prefillProfile", profile: "prefil", wantErr: "scheduling profile 'prefil' is not defined"},
		{name: "header_profile_prefill_profile_name_defined", pluginType: "header-profile-handler", param: "prefillProfileName", profile: "prefill"},
		{name: "header_profile_prefill_profile_name_undefined", pluginType: "header-profile-handler", param: "prefillProfileName", profile: "prefil", wantErr: "scheduling profile 'prefil' is not defined"},
		{name: "p2p_source_prefill_profile_name_defined", pluginType: "p2p-source-producer", param: "prefillProfileName", profile: "prefill"},
		{name: "p2p_source_prefill_profile_name_undefined", pluginType: "p2p-source-producer", param: "prefillProfileName", profile: "prefil", wantErr: "scheduling profile 'prefil' is not defined"},
		{name: "latency_reporter_prefill_profile_name_defined", pluginType: "latency-reporter", param: "prefillProfileName", profile: "prefill"},
		{name: "latency_reporter_prefill_profile_name_undefined", pluginType: "latency-reporter", param: "prefillProfileName", profile: "prefil", wantErr: "scheduling profile 'prefil' is not defined"},
		{name: "disagg_profiles_decode_defined", pluginType: "disagg-profile-handler", param: "profiles", profile: "{decode: prefill}"},
		{name: "disagg_profiles_decode_undefined", pluginType: "disagg-profile-handler", param: "profiles", profile: "{decode: prefil}", wantErr: "invalid profiles.decode of the 'disagg-profile-handler' profile handler - scheduling profile 'prefil' is not defined"},
		{name: "disagg_profiles_prefill_defined", pluginType: "disagg-profile-handler", param: "profiles", profile: "{prefill: prefill}"},
		{name: "disagg_profiles_prefill_undefined", pluginType: "disagg-profile-handler", param: "profiles", profile: "{prefill: prefil}", wantErr: "invalid profiles.prefill of the 'disagg-profile-handler' profile handler - scheduling profile 'prefil' is not defined"},
		{name: "disagg_profiles_encode_defined", pluginType: "disagg-profile-handler", param: "profiles", profile: "{encode: prefill}"},
		{name: "disagg_profiles_encode_undefined", pluginType: "disagg-profile-handler", param: "profiles", profile: "{encode: prefil}", wantErr: "invalid profiles.encode of the 'disagg-profile-handler' profile handler - scheduling profile 'prefil' is not defined"},
		{name: "disagg_profiles_unset", pluginType: "disagg-profile-handler", param: "profiles", profile: "{}"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			opts := runserver.NewOptions()
			opts.ConfigText = fmt.Sprintf(config, tt.pluginType, tt.param, tt.profile)
			opts.PoolName = "profile-name-test-pool"

			r := NewRunner()
			rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
			require.NoError(t, err)

			ds := datastore.NewDatastore(ctx, r.setupMetricsCollection(opts))
			_, err = r.parseConfigurationPhaseTwo(ctx, rawConfig, ds, opts.RefreshMetricsInterval)
			if tt.wantErr != "" {
				require.ErrorContains(t, err, tt.wantErr)
				return
			}
			require.NoError(t, err)
		})
	}
}
