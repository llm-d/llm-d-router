/*
Copyright 2025 The Kubernetes Authors.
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
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/utils/ptr"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/config"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/registry"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	extractormetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/bandselection"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/globalstrict"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/ordering/fcfs"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/composite"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/utilization"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/usagelimits"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/admitter/prefixcacheaware"
	reqdataprodprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/passthrough"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/systemone"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vertexai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmhttp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	sessionaffinityfilter "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/sessionaffinity"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/single"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/kvcacheutilization"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/queuedepth"
	sessionaffinityscorer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/sessionaffinity"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// Define constants for test plugins.
// Constants must match those used in testdata_test.go.
const (
	testPluginType             = "test-plugin"
	testPickerType             = "test-picker"
	testScorerType             = "test-scorer"
	testProfileHandler         = "test-profile-handler"
	testSourceType             = "test-source"
	testExtractorType          = "test-extractor"
	testWithDependencies       = "test-with-dependencies"
	testWithNestedDependencies = "test-with-nested-dependencies"
	testDrainFilterType        = "test-drain-filter"
	testProfileNameFilterType  = "test-profile-name-filter"

	testFeatureGate = "test-feature-gate"
)

type testCrossReplicaSyncer struct{}

func (testCrossReplicaSyncer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "test-syncer", Name: "test-syncer"}
}

func (testCrossReplicaSyncer) Set(context.Context, fwkdl.CrossReplicaSpec, string) error { return nil }

func (testCrossReplicaSyncer) Get(context.Context, fwkdl.CrossReplicaSpec, string) (any, bool, error) {
	return nil, false, nil
}

func (testCrossReplicaSyncer) Delete(context.Context, fwkdl.StateKey, string) error { return nil }

func (testCrossReplicaSyncer) GetOrSet(_ context.Context, _ fwkdl.StateKey, _ string, candidate any) (any, bool, error) {
	return candidate, false, nil
}

func TestBuildDataLayerConfigExposesCrossReplicaSyncerOnHandle(t *testing.T) {
	handle := fwkplugin.NewEppHandle(context.Background(), nil)
	syncer := &testCrossReplicaSyncer{}
	handle.AddPlugin("syncer", syncer)

	cfg, err := buildDataLayerConfig(&configapiv1.DataLayerConfig{
		CrossReplica: &configapiv1.CrossReplicaConfig{
			SyncerPluginRef: "syncer",
		},
	}, handle)
	require.NoError(t, err)
	require.Same(t, syncer, cfg.Syncer)
	require.Same(t, syncer, handle.CrossReplicaSyncer())
}

// uncoordinatedSyncer cannot serve GetOrSet.
type uncoordinatedSyncer struct{ testCrossReplicaSyncer }

func (uncoordinatedSyncer) CheckCoordination() error { return fwkdl.ErrCoordinationUnsupported }

type testCoordinationConsumer struct{ required bool }

func (testCoordinationConsumer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "test-coordination-consumer", Name: "consumer"}
}

func (c testCoordinationConsumer) RequiresCoordination() bool { return c.required }

func TestBuildDataLayerConfigRejectsSyncerWithoutRequiredCoordination(t *testing.T) {
	for name, tc := range map[string]struct {
		syncer   fwkdl.CrossReplicaSyncer
		required bool
		wantErr  bool
	}{
		"unsupported and required":     {syncer: &uncoordinatedSyncer{}, required: true, wantErr: true},
		"unsupported and not required": {syncer: &uncoordinatedSyncer{}, required: false},
		"supported and required":       {syncer: &testCrossReplicaSyncer{}, required: true},
	} {
		t.Run(name, func(t *testing.T) {
			handle := fwkplugin.NewEppHandle(context.Background(), nil)
			handle.AddPlugin("syncer", tc.syncer)
			handle.AddPlugin("screener", &testCoordinationConsumer{required: tc.required})
			_, err := buildDataLayerConfig(&configapiv1.DataLayerConfig{
				CrossReplica: &configapiv1.CrossReplicaConfig{SyncerPluginRef: "syncer"},
			}, handle)
			if !tc.wantErr {
				require.NoError(t, err)
				return
			}
			require.ErrorIs(t, err, fwkdl.ErrCoordinationUnsupported)
			require.ErrorContains(t, err, "plugin screener")
			require.Nil(t, handle.CrossReplicaSyncer(), "a rejected syncer is not exposed on the handle")
		})
	}
}

// --- Test: Phase 1 (Raw Loading & Static Defaults) ---

func TestLoadRawConfiguration(t *testing.T) {
	t.Parallel()

	// Register known feature gates for validation.
	RegisterFeatureGate(testFeatureGate, true)
	RegisterFeatureGate(flowcontrol.FeatureGate, false)

	queueScorerWeight := 2.0
	kvCacheUtilizationScorerWeight := 2.0
	prefixCacheScorerWeight := 3.0

	// The deprecated v1alpha1 document must converge on this v1 configuration.
	wantDeprecated := &configapiv1.EndpointPickerConfig{
		TypeMeta: metav1.TypeMeta{
			Kind:       "EndpointPickerConfig",
			APIVersion: configapiv1.GroupVersion.String(),
		},
		Plugins: []configapiv1.PluginSpec{
			{Name: "test1", Type: testPluginType, Parameters: json.RawMessage(`{"threshold":10}`)},
			{Name: "profileHandler", Type: testProfileHandler},
			{Name: testScorerType, Type: testScorerType, Parameters: json.RawMessage(`{"blockSize":32}`)},
			{Name: "testPicker", Type: testPickerType},
		},
		SchedulingProfiles: []configapiv1.SchedulingProfile{
			{
				Name: "default",
				Plugins: []configapiv1.SchedulingPlugin{
					{PluginRef: "test1"},
					{PluginRef: testScorerType, Weight: ptr.To(50.0)},
					{PluginRef: "testPicker"},
				},
			},
		},
		FeatureGates: configapiv1.FeatureGates{
			testFeatureGate,
			flowcontrol.FeatureGate,
		},
		FlowControl: &configapiv1.FlowControlConfig{
			SaturationDetector: &configapiv1.SaturationDetectorConfig{
				PluginRef: "utilization-detector",
			},
		},
	}

	tests := []struct {
		name         string
		configText   string
		want         *configapiv1.EndpointPickerConfig
		wantFeatures map[string]bool
		wantErr      bool
		wantErrMsg   string
		deprecated   bool
	}{
		{
			name:       "Success - Full Configuration",
			configText: successConfigText,
			want: &configapiv1.EndpointPickerConfig{
				TypeMeta: metav1.TypeMeta{
					Kind:       "EndpointPickerConfig",
					APIVersion: configapiv1.GroupVersion.String(),
				},
				Plugins: []configapiv1.PluginSpec{
					{Name: "test1", Type: testPluginType, Parameters: json.RawMessage(`{"threshold":10}`)},
					{Name: "profileHandler", Type: testProfileHandler},
					{Name: testScorerType, Type: testScorerType, Parameters: json.RawMessage(`{"blockSize":32}`)},
					{Name: "testPicker", Type: testPickerType},
				},
				SchedulingProfiles: []configapiv1.SchedulingProfile{
					{
						Name: "default",
						Plugins: []configapiv1.SchedulingPlugin{
							{PluginRef: "test1"},
							{PluginRef: testScorerType, Weight: ptr.To(50.0)},
							{PluginRef: "testPicker"},
						},
					},
				},
				FeatureGates: configapiv1.FeatureGates{
					testFeatureGate,
					flowcontrol.FeatureGate,
				},
				FlowControl: &configapiv1.FlowControlConfig{
					SaturationDetector: &configapiv1.SaturationDetectorConfig{
						PluginRef: "utilization-detector",
					},
				},
			},
			wantFeatures: map[string]bool{
				testFeatureGate:         true,
				flowcontrol.FeatureGate: true,
			},
			wantErr:    false,
			deprecated: false,
		},
		{
			name:       "Error - already removed Groupname",
			configText: errorRemovedGroupText,
			wantErr:    true,
			wantErrMsg: `no kind "EndpointPickerConfig" is registered for version "inference.networking.x-k8s.io/v1alpha1"`,
		},
		{
			name:       "Success - using deprecated API version v1alpha1",
			configText: successDeprecatedV1alpha1Text,
			want:       wantDeprecated,
			wantErr:    false,
			deprecated: true,
		},
		{
			name:       "Success - No Profiles",
			configText: successNoProfilesText,
			want: &configapiv1.EndpointPickerConfig{
				TypeMeta: metav1.TypeMeta{
					Kind:       "EndpointPickerConfig",
					APIVersion: configapiv1.GroupVersion.String(),
				},
				Plugins: []configapiv1.PluginSpec{
					{Name: "test1", Type: testPluginType, Parameters: json.RawMessage(`{"threshold":10}`)},
				},
				FeatureGates: configapiv1.FeatureGates{
					testFeatureGate + "=false",
				},
			},
			wantFeatures: map[string]bool{
				testFeatureGate:         false,
				flowcontrol.FeatureGate: false,
			},
			wantErr:    false,
			deprecated: false,
		},
		{
			name:       "Success - Default configuration",
			configText: "",
			want: &configapiv1.EndpointPickerConfig{
				TypeMeta: metav1.TypeMeta{
					APIVersion: configapiv1.GroupVersion.String(),
					Kind:       "EndpointPickerConfig",
				},
				FeatureGates: configapiv1.FeatureGates{}, // Empty means datalayer enabled (default behavior)
				Plugins: []configapiv1.PluginSpec{
					{
						Name: queuedepth.QueueScorerType,
						Type: queuedepth.QueueScorerType,
					},
					{
						Name: kvcacheutilization.KvCacheUtilizationScorerType,
						Type: kvcacheutilization.KvCacheUtilizationScorerType,
					},
					{
						Name: prefix.PrefixCacheScorerPluginType,
						Type: prefix.PrefixCacheScorerPluginType,
					},
					{
						Name: sourcemetrics.MetricsDataSourceType,
						Type: sourcemetrics.MetricsDataSourceType,
					},
					{
						Name: extractormetrics.MetricsExtractorType,
						Type: extractormetrics.MetricsExtractorType,
					},
				},
				SchedulingProfiles: []configapiv1.SchedulingProfile{
					{
						Name: "default",
						Plugins: []configapiv1.SchedulingPlugin{
							{
								PluginRef: queuedepth.QueueScorerType,
								Weight:    &queueScorerWeight,
							},
							{
								PluginRef: kvcacheutilization.KvCacheUtilizationScorerType,
								Weight:    &kvCacheUtilizationScorerWeight,
							},
							{
								PluginRef: prefix.PrefixCacheScorerPluginType,
								Weight:    &prefixCacheScorerWeight,
							},
						},
					},
				},
				DataLayer: &configapiv1.DataLayerConfig{
					Sources: []configapiv1.DataLayerSource{
						{
							PluginRef: sourcemetrics.MetricsDataSourceType,
							Extractors: []configapiv1.DataLayerExtractor{
								{PluginRef: extractormetrics.MetricsExtractorType},
							},
						},
					},
				},
			},
			wantFeatures: map[string]bool{
				testFeatureGate:         true,
				flowcontrol.FeatureGate: false,
			},
			wantErr:    false,
			deprecated: false,
		},
		{
			name:       "Success - Deprecated discovery.pluginRef",
			configText: successDeprecatedDiscoveryPluginRefText,
			want: &configapiv1.EndpointPickerConfig{
				TypeMeta: metav1.TypeMeta{
					Kind:       "EndpointPickerConfig",
					APIVersion: configapiv1.GroupVersion.String(),
				},
				Plugins: []configapiv1.PluginSpec{
					{Name: "maxScore", Type: "max-score-picker"},
					{Name: "my-disc", Type: "file-discovery"},
				},
				SchedulingProfiles: []configapiv1.SchedulingProfile{
					{
						Name: "default",
						Plugins: []configapiv1.SchedulingPlugin{
							{PluginRef: "maxScore"},
						},
					},
				},
				FeatureGates: configapiv1.FeatureGates{},
				DataLayer: &configapiv1.DataLayerConfig{
					Discovery: &configapiv1.DiscoveryConfig{
						Endpoints: &configapiv1.EndpointDiscoveryConfig{
							PluginRef: "my-disc",
						},
					},
				},
			},
			wantErr:    false,
			deprecated: true,
		},
		{
			name:       "Error - Removed Top-level SaturationDetector",
			configText: errorRemovedTopLevelSaturationDetectorText,
			wantErr:    true,
			wantErrMsg: `unknown field "saturationDetector"`,
		},
		{
			name:       "Error - Removed Top-level Parser",
			configText: errorRemovedTopLevelParserText,
			wantErr:    true,
			wantErrMsg: `unknown field "parser"`,
		},
		{
			name:       "Error - Invalid YAML",
			configText: errorBadYamlText,
			wantErr:    true,
			deprecated: false,
		},
		{
			name:       "Error - Unknown Feature Gate",
			configText: errorUnknownFeatureGateText,
			wantErr:    true,
			deprecated: false,
		},
		{
			name:       "Error - Bad Feature Gate",
			configText: errorBadFeatureGateText,
			wantErr:    true,
			deprecated: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			writer := &strings.Builder{}
			logger := logging.NewTestLoggerWithWriter(writer)

			got, featureGates, err := LoadRawConfig([]byte(tc.configText), logger)

			if tc.wantErr {
				require.Error(t, err, "Expected LoadRawConfig to fail")
				if tc.wantErrMsg != "" {
					require.ErrorContains(t, err, tc.wantErrMsg)
				}
				return
			}
			require.NoError(t, err, "Expected LoadRawConfig to succeed")
			diff := cmp.Diff(tc.want, got)
			require.Empty(t, diff, "Config mismatch (-want +got):\n%s", diff)

			if tc.wantFeatures != nil {
				diff = cmp.Diff(tc.wantFeatures, featureGates)
				require.Empty(t, diff, "Config feature gates mismatch (-want +got):\n%s", diff)
			}

			if strings.Contains(writer.String(), "deprecated") {
				require.True(t, tc.deprecated, "Deprecated configuration wasn't marked as deprecated")
			} else {
				require.False(t, tc.deprecated, "Valid configuration was marked as deprecated")
			}
		})
	}
}

// TestLoadRawConfigExtraGates verifies that flag-supplied feature gates are appended to the
// configuration's own featureGates list, and so take precedence over it. The rawConfig assertion
// matters as much as the map: InstantiateAndConfigure and validateConfig each re-derive gate from
// rawConfig.FeatureGates, so a gate applied only to the returned map would leave them disagreeing.
func TestLoadRawConfigExtraGates(t *testing.T) {
	t.Parallel()

	RegisterFeatureGate(testFeatureGate, true)
	RegisterFeatureGate(flowcontrol.FeatureGate, false)

	tests := []struct {
		name       string
		configText string
		extraGates []string
		wantGates  map[string]bool
		wantRaw    configapiv1.FeatureGates
		wantErr    bool
	}{
		{
			name:       "flag gate with no config",
			extraGates: []string{flowcontrol.FeatureGate},
			wantGates: map[string]bool{
				testFeatureGate:         true,
				flowcontrol.FeatureGate: true,
			},
			wantRaw: configapiv1.FeatureGates{flowcontrol.FeatureGate},
		},
		{
			name:       "flag explicit false overrides registered default",
			extraGates: []string{testFeatureGate + "=false"},
			wantGates: map[string]bool{
				testFeatureGate:         false,
				flowcontrol.FeatureGate: false,
			},
			wantRaw: configapiv1.FeatureGates{testFeatureGate + "=false"},
		},
		{
			name:       "bare flag gate overrides file's explicit false",
			configText: successNoProfilesText,
			extraGates: []string{testFeatureGate},
			wantGates: map[string]bool{
				testFeatureGate:         true,
				flowcontrol.FeatureGate: false,
			},
			wantRaw: configapiv1.FeatureGates{testFeatureGate + "=false", testFeatureGate},
		},
		{
			name: "no flag gates leaves config untouched",
			wantGates: map[string]bool{
				testFeatureGate:         true,
				flowcontrol.FeatureGate: false,
			},
			wantRaw: configapiv1.FeatureGates{},
		},
		{
			name:       "unregistered flag gate is rejected",
			extraGates: []string{"no-such-gate"},
			wantErr:    true,
		},
		{
			name:       "non-boolean flag value is rejected",
			extraGates: []string{flowcontrol.FeatureGate + "=notabool"},
			wantErr:    true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			logger := logging.NewTestLogger()

			got, gates, err := LoadRawConfig([]byte(tc.configText), logger, tc.extraGates...)

			if tc.wantErr {
				require.Error(t, err, "Expected LoadRawConfig to fail")
				return
			}
			require.NoError(t, err, "Expected LoadRawConfig to succeed")

			require.Empty(t, cmp.Diff(tc.wantGates, gates), "Resolved feature gates mismatch")
			require.Empty(t, cmp.Diff(tc.wantRaw, got.FeatureGates),
				"rawConfig.FeatureGates must carry the flag entries so later phases derive the same gates")
		})
	}
}

// --- Test: Phase 2 (Instantiation, System Defaulting, Deep Validation) ---

func TestPluginsWithDependencies(t *testing.T) {
	// Not parallel because it modifies global plugin registry.
	registerTestPlugins(t)

	tests := []struct {
		name        string
		configText  string
		wantErr     bool
		errContains string
	}{
		{
			name:       "pluginsInOrder",
			configText: pluginsInOrderText,
		},
		{
			name:       "pluginsOutOfOrder",
			configText: pluginsOutOfOrderText,
		},
		{
			name:       "maxSaturationDetectorSortsBeforeChildren",
			configText: maxSaturationDetectorSortsBeforeChildrenText,
		},
		{
			name:       "maxSaturationDetectorStageScoped",
			configText: maxSaturationDetectorStageScopedText,
		},
		{
			name:       "cacheAwareAdmitterListedBeforeItsDetector",
			configText: cacheAwareAdmitterBeforeDetectorText,
		},
		{
			name:        "cacheAwareAdmitterRefsMissingDetector",
			configText:  cacheAwareAdmitterMissingDetectorText,
			wantErr:     true,
			errContains: "nowhere",
		},
		{
			name:       "pluginsRefedByPointer",
			configText: pluginsRefedByPointerText,
		},
		{
			name:       "pluginsRefedInNesteding",
			configText: pluginsRefedInNestedingText,
		},
		{
			name:       "errorPluginsRefedInLoop",
			configText: errorPluginsRefedInLoopText,
			wantErr:    true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			logger := logging.NewTestLogger()

			// 1. Load Raw (Assuming valid yaml/structure for Phase 2 tests)
			rawConfig, _, err := LoadRawConfig([]byte(tc.configText), logger)
			if err != nil {
				// If we expected failure (and it failed early in Phase 1), success.
				if tc.wantErr {
					if tc.errContains != "" {
						require.ErrorContains(t, err, tc.errContains)
					}
					return
				}
				require.NoError(t, err, "Setup: LoadRawConfig failed")
			}

			// 2. Instantiate
			handle := testutils.NewTestHandle(context.Background())
			err = instantiatePlugins(rawConfig.Plugins, handle, logger)
			if tc.wantErr {
				require.Error(t, err, "Expected instantiatePlugins to fail")
				if tc.errContains != "" {
					require.ErrorContains(t, err, tc.errContains)
				}
				return
			}
			require.NoError(t, err, "Expected instantiatePlugins to succeed")
		})
	}
}

func TestInstantiateAndConfigure(t *testing.T) {
	// Not parallel because it modifies global plugin registry.
	registerTestPlugins(t)

	RegisterFeatureGate(testFeatureGate, true)
	RegisterFeatureGate(flowcontrol.FeatureGate, false)

	tests := []struct {
		name       string
		configText string
		wantErr    bool
		validate   func(t *testing.T, handle fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config)
	}{
		// --- Success Scenarios ---
		{
			name:       "Success - Complex Scheduler",
			configText: successSchedulerConfigText,
			wantErr:    false,
			validate: func(t *testing.T, handle fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				// 1. Verify all explicit plugins exist in the registry
				require.NotNil(t, handle.Plugin("testScorer"), "Explicit scorer should be instantiated")
				require.NotNil(t, handle.Plugin("maxScorePicker"), "Explicit picker should be instantiated")
				require.NotNil(t, handle.Plugin("profileHandler"), "Explicit profile handler should be instantiated")

				// 2. Verify Profile Integrity
				// We explicitly defined a picker, so the defaulter should NOT have added a second one.
				require.Len(t, rawCfg.SchedulingProfiles, 1)
				require.Len(t, rawCfg.SchedulingProfiles[0].Plugins, 2,
					"Profile should have exactly 2 plugins (Scorer + Explicit Picker)")

				// 3. Verify Weight Propagation
				// The YAML specified weight: 50. Ensure it wasn't overwritten by defaults.
				scorerRef := rawCfg.SchedulingProfiles[0].Plugins[0]
				require.Equal(t, "testScorer", scorerRef.PluginRef)
				require.NotNil(t, scorerRef.Weight)
				require.Equal(t, 50.0, *scorerRef.Weight, "Explicit weight of 50.0 should be preserved")

				// 4. Verify SaturationDetector Defaulting
				require.NotNil(t, cfg.SaturationDetector, "SaturationDetector should be defaulted if unspecified")
			},
		},
		{
			name:       "Success - composeFairnessIDs defaults off",
			configText: successSchedulerConfigText,
			wantErr:    false,
			validate: func(t *testing.T, _ fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.NotNil(t, rawCfg.RequestHandler)
				require.False(t, rawCfg.RequestHandler.ComposeFairnessIDs)
				require.False(t, cfg.ComposeFairnessIDs)
			},
		},
		{
			name:       "Success - composeFairnessIDs enabled",
			configText: successSchedulerConfigText + "\nrequestHandler:\n  composeFairnessIDs: true\n",
			wantErr:    false,
			validate: func(t *testing.T, _ fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.NotNil(t, rawCfg.RequestHandler)
				require.True(t, rawCfg.RequestHandler.ComposeFairnessIDs)
				require.True(t, cfg.ComposeFairnessIDs)
			},
		},
		{
			name:       "Success - requestStreamUsage defaults off",
			configText: successSchedulerConfigText,
			wantErr:    false,
			validate: func(t *testing.T, _ fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.NotNil(t, rawCfg.RequestHandler)
				require.False(t, rawCfg.RequestHandler.RequestStreamUsage)
				require.False(t, cfg.RequestStreamUsage)
			},
		},
		{
			name:       "Success - requestStreamUsage enabled",
			configText: successSchedulerConfigText + "\nrequestHandler:\n  requestStreamUsage: true\n",
			wantErr:    false,
			validate: func(t *testing.T, _ fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.NotNil(t, rawCfg.RequestHandler)
				require.True(t, rawCfg.RequestHandler.RequestStreamUsage)
				require.True(t, cfg.RequestStreamUsage)
			},
		},
		{
			name:       "Success - forwardInputControlHeaders defaults off",
			configText: successSchedulerConfigText,
			wantErr:    false,
			validate: func(t *testing.T, _ fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.False(t, rawCfg.RequestHandler.ForwardInputControlHeaders)
				require.False(t, cfg.ForwardInputControlHeaders)
			},
		},
		{
			name:       "Success - forwardInputControlHeaders enabled",
			configText: successSchedulerConfigText + "\nrequestHandler:\n  forwardInputControlHeaders: true\n",
			wantErr:    false,
			validate: func(t *testing.T, _ fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.True(t, rawCfg.RequestHandler.ForwardInputControlHeaders)
				require.True(t, cfg.ForwardInputControlHeaders)
			},
		},
		{
			name:       "Success - bodyFieldsSanitizationPolicy defaults to strip",
			configText: successSchedulerConfigText,
			wantErr:    false,
			validate: func(t *testing.T, _ fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.NotNil(t, rawCfg.RequestHandler)
				require.Empty(t, rawCfg.RequestHandler.BodyFieldsSanitizationPolicy)
				require.Equal(t, reqcommon.BodyFieldsSanitizationPolicyStrip, cfg.BodyFieldsSanitizationPolicy)
			},
		},
		{
			name:       "Success - bodyFieldsSanitizationPolicy strip",
			configText: successSchedulerConfigText + "\nrequestHandler:\n  bodyFieldsSanitizationPolicy: strip\n",
			wantErr:    false,
			validate: func(t *testing.T, _ fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.NotNil(t, rawCfg.RequestHandler)
				require.Equal(t, configapiv1.BodyFieldsSanitizationPolicyStrip, rawCfg.RequestHandler.BodyFieldsSanitizationPolicy)
				require.Equal(t, reqcommon.BodyFieldsSanitizationPolicyStrip, cfg.BodyFieldsSanitizationPolicy)
			},
		},
		{
			name:       "Success - bodyFieldsSanitizationPolicy reject",
			configText: successSchedulerConfigText + "\nrequestHandler:\n  bodyFieldsSanitizationPolicy: reject\n",
			wantErr:    false,
			validate: func(t *testing.T, _ fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.NotNil(t, rawCfg.RequestHandler)
				require.Equal(t, configapiv1.BodyFieldsSanitizationPolicyReject, rawCfg.RequestHandler.BodyFieldsSanitizationPolicy)
				require.Equal(t, reqcommon.BodyFieldsSanitizationPolicyReject, cfg.BodyFieldsSanitizationPolicy)
			},
		},
		{
			name:       "Success - bodyFieldsSanitizationPolicy trustCaller",
			configText: successSchedulerConfigText + "\nrequestHandler:\n  bodyFieldsSanitizationPolicy: trustCaller\n",
			wantErr:    false,
			validate: func(t *testing.T, _ fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.NotNil(t, rawCfg.RequestHandler)
				require.Equal(t, configapiv1.BodyFieldsSanitizationPolicyTrustCaller, rawCfg.RequestHandler.BodyFieldsSanitizationPolicy)
				require.Equal(t, reqcommon.BodyFieldsSanitizationPolicyTrustCaller, cfg.BodyFieldsSanitizationPolicy)
			},
		},
		{
			name:       "Error - invalid bodyFieldsSanitizationPolicy",
			configText: successSchedulerConfigText + "\nrequestHandler:\n  bodyFieldsSanitizationPolicy: allow\n",
			wantErr:    true,
		},
		{
			name:       "Success - httpAllowedPaths adds an exact path",
			configText: successSchedulerConfigText + "\nrequestHandler:\n  httpAllowedPaths:\n  - /v1/custom\n",
			validate: func(t *testing.T, _ fwkplugin.Handle, _ *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.True(t, cfg.ParserRegistry.AllowsHTTPPath("/v1/custom"))
				require.False(t, cfg.ParserRegistry.AllowsHTTPPath("/v1/custom/other"))
			},
		},
		{
			name:       "Error - httpAllowedPaths contains a wildcard",
			configText: successSchedulerConfigText + "\nrequestHandler:\n  httpAllowedPaths:\n  - /v1/*\n",
			wantErr:    true,
		},
		{
			name:       "Success - grpcAllowedMethods defaults to the health checks",
			configText: successSchedulerConfigText,
			wantErr:    false,
			validate: func(t *testing.T, _ fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.Empty(t, rawCfg.RequestHandler.GRPCAllowedMethods)
				require.True(t, cfg.ParserRegistry.AllowsGRPCMethod("/grpc.health.v1.Health/Check"))
				require.False(t, cfg.ParserRegistry.AllowsGRPCMethod("/vllm.Control/GetModelInfo"))
			},
		},
		{
			name:       "Success - grpcAllowedMethods adds a method",
			configText: successSchedulerConfigText + "\nrequestHandler:\n  grpcAllowedMethods:\n  - /vllm.Control/GetModelInfo\n",
			wantErr:    false,
			validate: func(t *testing.T, _ fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.Equal(t, []string{"/vllm.Control/GetModelInfo"}, rawCfg.RequestHandler.GRPCAllowedMethods)
				require.True(t, cfg.ParserRegistry.AllowsGRPCMethod("/vllm.Control/GetModelInfo"))
				require.False(t, cfg.ParserRegistry.AllowsGRPCMethod("/vllm.Control/Shutdown"))
			},
		},
		{
			name:       "Error - grpcAllowedMethods entry without a leading slash",
			configText: successSchedulerConfigText + "\nrequestHandler:\n  grpcAllowedMethods:\n  - vllm.Control/GetModelInfo\n",
			wantErr:    true,
		},
		{
			name:       "Success - Default Scorer Weight",
			configText: successWithNoWeightText,
			wantErr:    false,
			validate: func(t *testing.T, _ fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.Len(t, rawCfg.SchedulingProfiles, 1, "Unexpected profile structure")
				require.Len(t, rawCfg.SchedulingProfiles[0].Plugins, 2, "Expected Scorer + Default Picker")
				w := rawCfg.SchedulingProfiles[0].Plugins[0].Weight
				require.NotNil(t, w, "Weight should not be nil")
				require.Equal(t, 1.0, *w, "Expected default scorer weight of 1.0")
			},
		},
		{
			name:       "Success - Default Profile Handler Injection",
			configText: successWithNoProfileHandlersText,
			wantErr:    false,
			validate: func(t *testing.T, handle fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.True(t, hasPluginType(handle, single.SingleProfileHandlerType),
					"Defaults: SingleProfileHandler was not injected")
			},
		},
		{
			name:       "Success - Flow Control No-Endpoint TTL Follows Default",
			configText: successFlowControlInheritedTTLText,
			wantErr:    false,
			validate: func(t *testing.T, _ fwkplugin.Handle, _ *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.NotNil(t, cfg.FlowControlConfig, "FlowControl config should have been loaded")
				require.NotNil(t, cfg.FlowControlConfig.Controller, "Controller config should be present")
				require.Equal(t, time.Duration(0), cfg.FlowControlConfig.Controller.DefaultRequestTTL,
					"an explicit 0s should disable eviction while the pool has endpoints")
				require.Equal(t, time.Duration(0), cfg.FlowControlConfig.Controller.NoEndpointRequestTTL,
					"an unset no-endpoint budget should follow defaultRequestTTL, so 0s disables eviction in both regimes")
			},
		},
		{
			name:       "Success - Picker Before Scorer",
			configText: successPickerBeforeScorerText,
			wantErr:    false,
			validate: func(t *testing.T, _ fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.Len(t, rawCfg.SchedulingProfiles, 1)
				prof := rawCfg.SchedulingProfiles[0]
				require.Equal(t, "test-picker", prof.Plugins[0].PluginRef, "Picker should be the first plugin")
				require.Equal(t, "test-scorer", prof.Plugins[1].PluginRef, "Scorer should be the second plugin")
				scorerWeight := prof.Plugins[1].Weight
				require.NotNil(t, scorerWeight, "Scorer weight should be set (defaulted)")
				require.Equal(t, 1.0, *scorerWeight, "Scorer weight should default to 1.0")
			},
		},
		{
			name:       "Success - Flow Control Config",
			configText: successFlowControlConfigText,
			wantErr:    false,
			validate: func(t *testing.T, handle fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.NotNil(t, rawCfg.FlowControl, "FlowControl config should be present in raw config")
				require.NotNil(t, cfg.FlowControlConfig, "FlowControl config should have been loaded")
				require.NotNil(t, cfg.FlowControlConfig.Registry, "Registry config should be present")
				require.Equal(t, uint64(1024), cfg.FlowControlConfig.Registry.MaxBytes, "MaxBytes should match yaml")
				require.NotNil(t, cfg.FlowControlConfig.Controller, "Controller config should be present")
				require.Equal(t, 1*time.Minute, cfg.FlowControlConfig.Controller.DefaultRequestTTL, "DefaultRequestTTL should match yaml")
				require.Equal(t, 5*time.Minute, cfg.FlowControlConfig.Controller.NoEndpointRequestTTL,
					"NoEndpointRequestTTL should match yaml")
				require.Equal(t, 1*time.Second, cfg.FlowControlConfig.Controller.ExpiryCleanupInterval, "ExpiryCleanupInterval should use default")

				// Verify plugins were injected into the Raw Config.
				foundFairness := false
				foundOrdering := false
				for _, p := range rawCfg.Plugins {
					if p.Name == "global-strict-fairness-policy" {
						foundFairness = true
					}
					if p.Name == "fcfs-ordering-policy" {
						foundOrdering = true
					}
				}
				require.True(t, foundFairness, "Loader should inject global-strict-fairness-policy")
				require.True(t, foundOrdering, "Loader should inject fcfs-ordering-policy")

				// Verify plugins exist in the Handle (Runtime).
				require.NotNil(t, handle.Plugin("global-strict-fairness-policy"),
					"Fairness policy should be instantiated in handle")
				require.NotNil(t, handle.Plugin("fcfs-ordering-policy"), "Ordering policy should be instantiated in handle")

				// Verify Registry Config wired them up.
				require.NotNil(t, cfg.FlowControlConfig.Registry.DefaultPriorityBand.OrderingPolicy,
					"DefaultPriorityBand should have a hydrated OrderingPolicy instance (plugin resolution failed)")
				require.NotNil(t, cfg.FlowControlConfig.Registry.DefaultPriorityBand.FairnessPolicy,
					"DefaultPriorityBand should have a hydrated FairnessPolicy instance (plugin resolution failed)")
				require.Equal(t, registry.DefaultOrderingPolicyRef,
					cfg.FlowControlConfig.Registry.DefaultPriorityBand.OrderingPolicy.TypedName().Name,
					"DefaultPriorityBand should automatically be configured with the system default Ordering Policy")
				require.Equal(t, registry.DefaultFairnessPolicyRef,
					cfg.FlowControlConfig.Registry.DefaultPriorityBand.FairnessPolicy.TypedName().Name,
					"DefaultPriorityBand should automatically be configured with the system default Fairness Policy")
			},
		},
		{
			name:       "Ignored - Flow Control Config Present but FeatureGate Disabled",
			configText: successflowControlConfigDisabledText,
			wantErr:    false,
			validate: func(t *testing.T, handle fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.NotNil(t, rawCfg.FlowControl, "Raw config should parse the struct")
				require.Nil(t, cfg.FlowControlConfig, "Internal config should be nil when FeatureGate is disabled")
			},
		},
		{
			name:       "Success - Complex Flow Control Config",
			configText: successComplexFlowControlConfigText,
			wantErr:    false,
			validate: func(t *testing.T, handle fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.NotNil(t, cfg.FlowControlConfig, "FlowControl config should be loaded")
				require.Contains(t, cfg.FlowControlConfig.Registry.PriorityBands, 100, "Should contain priority band 100")
				band := cfg.FlowControlConfig.Registry.PriorityBands[100]
				require.NotNil(t, band.DefaultRequestTTL)
				require.Equal(t, 5*time.Minute, *band.DefaultRequestTTL)
				unboundedBand := cfg.FlowControlConfig.Registry.PriorityBands[-1]
				require.NotNil(t, unboundedBand.DefaultRequestTTL)
				require.Zero(t, *unboundedBand.DefaultRequestTTL)

				// Verify custom policies.
				require.Equal(t, "customFCFS", band.OrderingPolicy.TypedName().Name,
					"Should use custom ordering policy name")
				require.Equal(t, fcfs.FCFSOrderingPolicyType, band.OrderingPolicy.TypedName().Type,
					"Should be FCFS type")
				require.Equal(t, "customFairness", band.FairnessPolicy.TypedName().Name,
					"Should use custom fairness policy name")
				require.Equal(t, globalstrict.GlobalStrictFairnessPolicyType, band.FairnessPolicy.TypedName().Type,
					"Should be GlobalStrict type")
			},
		},
		{
			name:       "Success - Parser Config",
			configText: successParserConfigText,
			wantErr:    false,
			validate: func(t *testing.T, handle fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.NotNil(t, cfg.ParserRegistry, "Parser registry should be loaded")
				parsers := cfg.ParserRegistry.Parsers()
				require.Len(t, parsers, 1, "Should have one parser")
				require.Equal(t, "openai-parser", parsers[0].TypedName().Name, "Should have openai parser name")
				require.Equal(t, openai.OpenAIParserType, parsers[0].TypedName().Type, "Should contain openai parser type")
			},
		},
		{
			name:       "Success - Config without parser and default parsers are injected",
			configText: successWithNoParserConfigText,
			wantErr:    false,
			validate: func(t *testing.T, handle fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.NotNil(t, cfg.ParserRegistry, "Parser registry should be loaded")
				parsers := cfg.ParserRegistry.Parsers()
				require.Len(t, parsers, 5, "Should have the four default parsers plus the passthrough fallback")
				require.Equal(t, "openai-parser", parsers[0].TypedName().Name)
				require.Equal(t, openai.OpenAIParserType, parsers[0].TypedName().Type)
				require.Equal(t, "anthropic-parser", parsers[1].TypedName().Name)
				require.Equal(t, anthropic.AnthropicParserType, parsers[1].TypedName().Type)
				require.Equal(t, "vllmhttp-parser", parsers[2].TypedName().Name)
				require.Equal(t, vllmhttp.VllmHTTPParserType, parsers[2].TypedName().Type)
				require.Equal(t, "systemone-parser", parsers[3].TypedName().Name)
				require.Equal(t, systemone.SystemOneParserType, parsers[3].TypedName().Type)
				require.Equal(t, passthrough.PassthroughParserType, parsers[4].TypedName().Type,
					"Passthrough is last so it does not shadow the claimed parsers")
			},
		},
		{
			name:       "Success - Parser Config With Name",
			configText: successParserWithNameConfigText,
			wantErr:    false,
			validate: func(t *testing.T, handle fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.NotNil(t, cfg.ParserRegistry, "Parser registry should be loaded")
				parsers := cfg.ParserRegistry.Parsers()
				require.Len(t, parsers, 1, "Should have one parser")
				require.Equal(t, "openaiParser", parsers[0].TypedName().Name, "Should have openai parser name")
				require.Equal(t, openai.OpenAIParserType, parsers[0].TypedName().Type, "Should contain openai parser type")
			},
		},
		{
			name:       "Success - Multiple Parsers Config",
			configText: successMultipleParsersConfigText,
			wantErr:    false,
			validate: func(t *testing.T, handle fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.NotNil(t, cfg.ParserRegistry, "Parser registry should be loaded")
				parsers := cfg.ParserRegistry.Parsers()
				require.Len(t, parsers, 2, "Should have two parsers")
				require.Equal(t, "openai-parser", parsers[0].TypedName().Name, "First parser should be openai-parser")
				require.Equal(t, "secondParser", parsers[1].TypedName().Name, "Second parser should be secondParser")
			},
		},
		{
			name:       "Success - Explicit parsers keep their own fallback",
			configText: successExplicitPassthroughConfigText,
			wantErr:    false,
			validate: func(t *testing.T, handle fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.NotNil(t, cfg.ParserRegistry, "Parser registry should be loaded")
				parsers := cfg.ParserRegistry.Parsers()
				require.Len(t, parsers, 2, "Explicit parsers are used as given")
				require.Equal(t, "openai-parser", parsers[0].TypedName().Name)
				require.Equal(t, "myFallback", parsers[1].TypedName().Name,
					"The operator's own fallback is kept, under its own name")
				require.Equal(t, passthrough.PassthroughParserType, parsers[1].TypedName().Type)
			},
		},
		// --- Instantiation Errors ---
		{
			name:       "Error (Instantiation) - Missing Type Field",
			configText: errorBadPluginReferenceText,
			wantErr:    true,
		},
		{
			name:       "Error (Instantiation) - Unknown Plugin Type",
			configText: errorBadPluginReferencePluginText,
			wantErr:    true,
		},
		{
			name:       "Error (Instantiation) - Invalid JSON Parameters",
			configText: errorBadPluginJSONText,
			wantErr:    true,
		},
		{
			name:       "Error (Instantiation) - Duplicate Plugin Name",
			configText: errorDuplicatePluginText,
			wantErr:    true,
		},

		// --- Deep Validation Errors ---
		{
			name:       "Error (Deep Validation) - Missing Profile Name",
			configText: errorNoProfileNameText,
			wantErr:    true,
		},
		{
			name:       "Error (Deep Validation) - Missing PluginRef in Profile",
			configText: errorBadProfilePluginText,
			wantErr:    true,
		},
		{
			name:       "Error (Deep Validation) - Profile References Undefined Plugin",
			configText: errorBadProfilePluginRefText,
			wantErr:    true,
		},
		{
			name:       "Error (Deep Validation) - Duplicate Profile Name",
			configText: errorDuplicateProfileText,
			wantErr:    true,
		},
		{
			name:       "Error (Deep Validation) - Plugin References Undefined Profile",
			configText: errorPluginReferencesUndefinedProfileText,
			wantErr:    true,
		},
		{
			name:       "Success (Deep Validation) - Plugin References Defined Profile",
			configText: successPluginReferencesDefinedProfileText,
			wantErr:    false,
		},
		{
			name:       "Success (Deep Validation) - Plugin Omits Optional Profile",
			configText: successPluginOmitsProfileText,
			wantErr:    false,
		},
		{
			name:       "Success (Deep Validation) - Plugin References Implicit Default Profile",
			configText: successPluginReferencesImplicitDefaultProfileText,
			wantErr:    false,
		},

		// --- Feature Validation: Scheduling ---
		{
			name:       "Error (Scheduling) - Two Pickers in One Profile",
			configText: errorTwoPickersText,
			wantErr:    true,
		},
		{
			name:       "Error (Scheduling) - Duplicate PluginRef in One Profile",
			configText: errorDuplicatePluginRefInProfileText,
			wantErr:    true,
		},
		{
			name:       "Error (Scheduling) - Multiple Profile Handlers",
			configText: errorTwoProfileHandlersText,
			wantErr:    true,
		},
		{
			name:       "Error (Scheduling) - Missing Profile Handler",
			configText: errorNoProfileHandlersText,
			wantErr:    true,
		},
		{
			name:       "Error (Scheduling) - Multi-Profile with Single Handler",
			configText: errorMultiProfilesUseSingleProfileHandlerText,
			wantErr:    true,
		},

		// --- Feature Validation: Data Layer ---
		{
			name:       "Success (DataLayer) - Enabled by default with no feature gates",
			configText: successDataLayerAutoDefaultText,
			wantErr:    false,
			validate: func(t *testing.T, handle fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.NotNil(t, rawCfg.DataLayer, "Data section should be injected by default")
				require.Len(t, rawCfg.DataLayer.Sources, 1, "Should have one default source")
				require.Equal(t, sourcemetrics.MetricsDataSourceType, rawCfg.DataLayer.Sources[0].PluginRef)
				require.Len(t, rawCfg.DataLayer.Sources[0].Extractors, 1)
				require.Equal(t, extractormetrics.MetricsExtractorType, rawCfg.DataLayer.Sources[0].Extractors[0].PluginRef)
				require.NotNil(t, cfg.DataConfig, "DataConfig should be built")
				require.NotNil(t, handle.Plugin(sourcemetrics.MetricsDataSourceType), "MetricsDataSource plugin should be instantiated")
				require.NotNil(t, handle.Plugin(extractormetrics.MetricsExtractorType), "MetricsExtractor plugin should be instantiated")
			},
		},
		{
			name:       "Success (DataLayer) - Empty dataLayer section injects defaults (additive)",
			configText: successDataLayerNoSourcesText,
			wantErr:    false,
			validate: func(t *testing.T, handle fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.NotNil(t, rawCfg.DataLayer, "DataLayer section should be present")
				require.Len(t, rawCfg.DataLayer.Sources, 1, "Default metrics source should be injected")
				require.Equal(t, sourcemetrics.MetricsDataSourceType, rawCfg.DataLayer.Sources[0].PluginRef)
				require.NotNil(t, handle.Plugin(sourcemetrics.MetricsDataSourceType), "MetricsDataSource should be instantiated")
				require.NotNil(t, handle.Plugin(extractormetrics.MetricsExtractorType), "MetricsExtractor should be instantiated")
				require.NotNil(t, cfg.DataConfig)
				require.Len(t, cfg.DataConfig.Sources, 1)
			},
		},
		{
			name:       "Success (DataLayer) - injectDefaults: false suppresses injection",
			configText: successDataLayerOptOutText,
			wantErr:    false,
			validate: func(t *testing.T, handle fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.NotNil(t, rawCfg.DataLayer)
				require.Empty(t, rawCfg.DataLayer.Sources, "No sources should be present when InjectDefaults is false")
				require.Nil(t, handle.Plugin(sourcemetrics.MetricsDataSourceType), "MetricsDataSource should not be instantiated")
				require.Nil(t, handle.Plugin(extractormetrics.MetricsExtractorType), "MetricsExtractor should not be instantiated")
				require.NotNil(t, cfg.DataConfig, "DataConfig is built but empty")
				require.Empty(t, cfg.DataConfig.Sources)
			},
		},
		{
			name:       "Success (DataLayer) - Explicit non-metrics source gets defaults injected too",
			configText: successDataLayerExplicitConfigText,
			wantErr:    false,
			validate: func(t *testing.T, handle fwkplugin.Handle, rawCfg *configapiv1.EndpointPickerConfig, cfg *config.Config) {
				require.NotNil(t, rawCfg.DataLayer, "Data config should be present")
				require.Len(t, rawCfg.DataLayer.Sources, 2, "User source + injected metrics source")
				pluginRefs := []string{rawCfg.DataLayer.Sources[0].PluginRef, rawCfg.DataLayer.Sources[1].PluginRef}
				require.Contains(t, pluginRefs, "testSource", "User source should be preserved")
				require.Contains(t, pluginRefs, sourcemetrics.MetricsDataSourceType, "Default metrics source should be injected")
			},
		},
		{
			name:       "Error (DataLayer) - Bad Source Reference",
			configText: errorBadSourceReferenceText,
			wantErr:    true,
		},
		{
			name:       "Error (DataLayer) - Bad Extractor Reference",
			configText: errorBadExtractorReferenceText,
			wantErr:    true,
		},

		// --- Feature Validation: Flow Control ---
		{
			name:       "Error (FlowControl) - Missing Policy Plugin",
			configText: errorFlowControlMissingPluginText,
			wantErr:    true,
		},
		{
			name:       "Error (FlowControl) - Wrong Plugin Type",
			configText: errorFlowControlWrongPluginTypeText,
			wantErr:    true,
		},

		// --- Feature Parser: Custom Parser
		{
			name:       "Error (Parser) - Wrong Plugin Type",
			configText: errorParserWrongPluginTypeText,
			wantErr:    true,
		},
		{
			name:       "Error (Parser) - Wrong Parser Name",
			configText: errorParserWrongPluginNameText,
			wantErr:    true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			logger := logging.NewTestLogger()

			// 1. Load Raw (Assuming valid yaml/structure for Phase 2 tests)
			rawConfig, _, err := LoadRawConfig([]byte(tc.configText), logger)
			if err != nil {
				// If we expected failure (and it failed early in Phase 1), success.
				if tc.wantErr {
					return
				}
				require.NoError(t, err, "Setup: LoadRawConfig failed")
			}

			// 2. Instantiate & Configure
			handle := testutils.NewTestHandleWithSchedulingProfiles(context.Background(), SchedulingProfileNames(rawConfig))
			cfg, err := InstantiateAndConfigure(rawConfig, handle, logger)

			if tc.wantErr {
				require.Error(t, err, "Expected InstantiateAndConfigure to fail")
				return
			}
			require.NoError(t, err, "Expected InstantiateAndConfigure to succeed")

			if tc.validate != nil {
				tc.validate(t, handle, rawConfig, cfg)
			}
		})
	}
}

func TestInstantiateAndConfigureDefaultConfig(t *testing.T) {
	// Not parallel because it temporarily replaces entries in the global plugin registry.
	registerTestPlugins(t)

	// registerTestPlugins installs a mock utilization detector, and the loader
	// package registers no real scorers. Swap in the production factories for the
	// plugins the default profile depends on so the test exercises the same
	// implementations the EPP runs, then restore the registry for the other tests.
	useRealFactories(t, map[string]fwkplugin.FactoryFunc{
		utilization.UtilizationDetectorType:             utilization.UtilizationDetectorFactory,
		queuedepth.QueueScorerType:                      queuedepth.QueueScorerFactory,
		kvcacheutilization.KvCacheUtilizationScorerType: kvcacheutilization.KvCacheUtilizationScorerFactory,
	})

	logger := logging.NewTestLogger()

	// No configuration text: this is the path the EPP takes when it starts
	// without a config file, and it must produce the documented defaults.
	rawConfig, _, err := LoadRawConfig(nil, logger)
	require.NoError(t, err, "the built-in default configuration must load")

	handle := testutils.NewTestHandle(context.Background())
	cfg, err := InstantiateAndConfigure(rawConfig, handle, logger)
	require.NoError(t, err, "the built-in default configuration must instantiate")

	// The default saturation detector must implement Filter. If it stops doing
	// so, ensureSaturationDetector stops injecting it into every profile and
	// nothing else in this package would notice.
	require.NotNil(t, cfg.SaturationDetector, "a saturation detector should be defaulted")
	detector := handle.Plugin(utilization.UtilizationDetectorType)
	require.NotNil(t, detector, "the default utilization detector should be instantiated")
	_, isFilter := detector.(fwksched.Filter)
	require.True(t, isFilter,
		"the default utilization detector must implement Filter, or the loader stops adding it to every default profile")
	require.Equal(t, utilization.UtilizationDetectorType,
		rawConfig.FlowControl.SaturationDetector.PluginRef, "the utilization detector should be the configured saturation detector")

	// The effective default profile: three weighted scorers, the max-score
	// picker, and the utilization filter that the saturation detector injection
	// appends.
	require.Len(t, rawConfig.SchedulingProfiles, 1, "default configuration should have a single profile")
	profile := rawConfig.SchedulingProfiles[0]
	require.Equal(t, "default", profile.Name)
	wantProfilePlugins := []configapiv1.SchedulingPlugin{
		{PluginRef: queuedepth.QueueScorerType, Weight: ptr.To(2.0)},
		{PluginRef: kvcacheutilization.KvCacheUtilizationScorerType, Weight: ptr.To(2.0)},
		{PluginRef: prefix.PrefixCacheScorerPluginType, Weight: ptr.To(3.0)},
		{PluginRef: maxscore.MaxScorePickerType},
		{PluginRef: utilization.UtilizationDetectorType},
	}
	if diff := cmp.Diff(wantProfilePlugins, profile.Plugins); diff != "" {
		t.Errorf("unexpected default profile plugins (-want +got):\n%s", diff)
	}
	require.True(t, hasPluginType(handle, single.SingleProfileHandlerType),
		"the single profile handler should be defaulted for a single-profile configuration")

	// The scheduler is built from those weights, and the filter and picker are
	// classified into their roles.
	schedulerConfig := cfg.SchedulerConfig.String()
	for _, want := range []string{
		queuedepth.QueueScorerType,
		kvcacheutilization.KvCacheUtilizationScorerType,
		prefix.PrefixCacheScorerPluginType,
		maxscore.MaxScorePickerType,
		utilization.UtilizationDetectorType,
	} {
		require.Contains(t, schedulerConfig, want, "the scheduler config should include %q", want)
	}

	// The default parsers keep their order: passthrough claims no path and is
	// last so it does not shadow the specific parsers.
	require.NotNil(t, cfg.ParserRegistry, "a parser registry should be defaulted")
	parsers := cfg.ParserRegistry.Parsers()
	require.Len(t, parsers, 5, "the five default parsers should be configured")
	require.Equal(t, []string{
		openai.OpenAIParserType,
		anthropic.AnthropicParserType,
		vllmhttp.VllmHTTPParserType,
		systemone.SystemOneParserType,
		passthrough.PassthroughParserType,
	}, []string{
		parsers[0].TypedName().Type,
		parsers[1].TypedName().Type,
		parsers[2].TypedName().Type,
		parsers[3].TypedName().Type,
		parsers[4].TypedName().Type,
	})

	// The data layer defaults to scraping the metrics endpoint.
	require.NotNil(t, cfg.DataConfig, "a data layer config should be defaulted")
	require.Len(t, cfg.DataConfig.Sources, 1, "the metrics source should be the only default data source")
	require.Equal(t, sourcemetrics.MetricsDataSourceType, cfg.DataConfig.Sources[0].Plugin.TypedName().Type)
}

func TestInstantiateAndConfigureRejectsNonSchedulingPlugins(t *testing.T) {
	registerTestPlugins(t)

	for _, pluginType := range []string{
		reqdataprodprefix.ApproxPrefixCachePluginType,
		openai.OpenAIParserType,
		single.SingleProfileHandlerType,
		testSourceType,
	} {
		t.Run(pluginType, func(t *testing.T) {
			const text = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: %s
- type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: max-score-picker
`
			logger := logging.NewTestLogger()
			for _, inProfile := range []bool{false, true} {
				t.Run(fmt.Sprintf("inProfile=%t", inProfile), func(t *testing.T) {
					configText := fmt.Sprintf(text, pluginType)
					if inProfile {
						configText += fmt.Sprintf("  - pluginRef: %s\n", pluginType)
					}
					rawConfig, _, err := LoadRawConfig([]byte(configText), logger)
					require.NoError(t, err)
					handle := testutils.NewTestHandle(t.Context())
					_, err = InstantiateAndConfigure(rawConfig, handle, logger)
					if inProfile {
						require.ErrorContains(t, err, fmt.Sprintf("failed to add plugin '%s' to profile 'default'", pluginType))
						require.ErrorContains(t, err, "must implement Filter, Scorer, or Picker")
					} else {
						require.NoError(t, err)
						require.NotNil(t, handle.Plugin(pluginType))
					}
				})
			}
		})
	}
}

func TestProfileWithoutPickerGetsDefaultPicker(t *testing.T) {
	registerTestPlugins(t)

	tests := []struct {
		name       string
		configText string
		wantPicker string
	}{
		{
			name: "only another picker type is configured",
			configText: `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: profileHandler
  type: test-profile-handler
- type: test-scorer
- name: otherPicker
  type: test-picker
schedulingProfiles:
- name: a
  plugins:
  - pluginRef: otherPicker
- name: b
  plugins:
  - pluginRef: test-scorer
`,
			wantPicker: "otherPicker",
		},
		{
			name: "configured max-score-picker is reused next to another picker type",
			configText: `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: profileHandler
  type: test-profile-handler
- type: test-scorer
- name: otherPicker
  type: test-picker
- name: myMaxScore
  type: max-score-picker
schedulingProfiles:
- name: a
  plugins:
  - pluginRef: otherPicker
- name: b
  plugins:
  - pluginRef: myMaxScore
- name: c
  plugins:
  - pluginRef: test-scorer
`,
			wantPicker: "myMaxScore",
		},
		{
			name: "first configured max-score-picker is used",
			configText: `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: profileHandler
  type: test-profile-handler
- type: test-scorer
- name: firstMaxScore
  type: max-score-picker
- name: secondMaxScore
  type: max-score-picker
schedulingProfiles:
- name: a
  plugins:
  - pluginRef: secondMaxScore
- name: b
  plugins:
  - pluginRef: test-scorer
`,
			wantPicker: "firstMaxScore",
		},
		{
			name: "first configured picker is used when none is a max-score-picker",
			configText: `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: profileHandler
  type: test-profile-handler
- type: test-scorer
- name: firstPicker
  type: test-picker
- name: secondPicker
  type: test-picker
schedulingProfiles:
- name: a
  plugins:
  - pluginRef: secondPicker
- name: b
  plugins:
  - pluginRef: test-scorer
`,
			wantPicker: "firstPicker",
		},
		{
			name: "no picker is configured",
			configText: `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: profileHandler
  type: test-profile-handler
- type: test-scorer
schedulingProfiles:
- name: a
  plugins:
  - pluginRef: test-scorer
- name: b
  plugins:
  - pluginRef: test-scorer
`,
			wantPicker: maxscore.MaxScorePickerType,
		},
	}

	logger := logging.NewTestLogger()
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			// The loader keeps plugins in a map, so repeat to cover its iteration orders.
			for range 20 {
				rawConfig, _, err := LoadRawConfig([]byte(tc.configText), logger)
				require.NoError(t, err)
				handle := testutils.NewTestHandle(t.Context())
				_, err = InstantiateAndConfigure(rawConfig, handle, logger)
				require.NoError(t, err)

				last := rawConfig.SchedulingProfiles[len(rawConfig.SchedulingProfiles)-1]
				var pickers []string
				for _, ref := range last.Plugins {
					if _, ok := handle.Plugin(ref.PluginRef).(fwksched.Picker); ok {
						pickers = append(pickers, ref.PluginRef)
					}
				}
				require.Equal(t, []string{tc.wantPicker}, pickers, "profile %q", last.Name)
			}
		})
	}
}

func TestDefaultProfileKeepsConfigOrder(t *testing.T) {
	registerTestPlugins(t)
	fwkplugin.Register(bylabel.DecodeRoleType, fwkplugin.StabilityStable, bylabel.DecodeRoleFactory)
	fwkplugin.Register(bylabel.PrefillRoleType, fwkplugin.StabilityStable, bylabel.PrefillRoleFactory)

	const configText = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: profileHandler
  type: test-profile-handler
- name: first-filter
  type: decode-filter
- name: second-filter
  type: prefill-filter
- name: first-scorer
  type: test-scorer
- name: second-scorer
  type: test-scorer
- name: picker
  type: test-picker
`
	want := []string{"first-filter", "second-filter", "first-scorer", "second-scorer", "picker"}

	logger := logging.NewTestLogger()
	// The loader keeps plugins in a map, so repeat to cover its iteration orders.
	for range 20 {
		rawConfig, _, err := LoadRawConfig([]byte(configText), logger)
		require.NoError(t, err)
		handle := testutils.NewTestHandle(t.Context())
		_, err = InstantiateAndConfigure(rawConfig, handle, logger)
		require.NoError(t, err)

		require.Len(t, rawConfig.SchedulingProfiles, 1)
		got := make([]string, 0, len(rawConfig.SchedulingProfiles[0].Plugins))
		for _, ref := range rawConfig.SchedulingProfiles[0].Plugins {
			got = append(got, ref.PluginRef)
		}
		require.Equal(t, want, got)
	}
}

func TestSessionAffinityProfileNameValidation(t *testing.T) {
	registerTestPlugins(t)
	fwkplugin.Register(sessionaffinityfilter.SessionAffinityType, fwkplugin.StabilityStable, sessionaffinityfilter.Factory)
	fwkplugin.Register(sessionaffinityfilter.MultiClusterFilterType, fwkplugin.StabilityStable, sessionaffinityfilter.MultiClusterFactory)
	fwkplugin.Register(sessionaffinityscorer.SessionAffinityType, fwkplugin.StabilityStable, sessionaffinityscorer.Factory)

	const text = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: affinity
  type: %s
  parameters:
    strategy: %s
    profileName: %s
- name: profileHandler
  type: test-profile-handler
schedulingProfiles:
- name: prefill
  plugins:
  - pluginRef: affinity
- name: decode
  plugins:
  - pluginRef: affinity
`
	for _, pluginType := range []string{
		sessionaffinityfilter.SessionAffinityType,
		sessionaffinityfilter.MultiClusterFilterType,
		sessionaffinityscorer.SessionAffinityType,
	} {
		for _, strategy := range []string{"encoded_endpoint_header", "session_id"} {
			t.Run(pluginType+"/"+strategy, func(t *testing.T) {
				logger := logging.NewTestLogger()
				for _, tc := range []struct {
					profileName string
					wantErr     string
				}{
					{profileName: "prefill"},
					{profileName: "prefil", wantErr: "scheduling profile 'prefil' is not defined"},
				} {
					rawConfig, _, err := LoadRawConfig([]byte(fmt.Sprintf(text, pluginType, strategy, tc.profileName)), logger)
					require.NoError(t, err)
					handle := testutils.NewTestHandleWithSchedulingProfiles(t.Context(), SchedulingProfileNames(rawConfig))
					_, err = InstantiateAndConfigure(rawConfig, handle, logger)
					if tc.wantErr == "" {
						require.NoError(t, err, "profileName %q", tc.profileName)
					} else {
						require.ErrorContains(t, err, tc.wantErr)
					}
				}
			})
		}
	}
}

// TestFlowControlConfigIgnoredWarning verifies that a flowControl config section combined with a
// disabled flowControl feature gate logs a warning that the settings are ignored, and that the
// warning stays silent otherwise. The silent cases carry the weight here: ensureSaturationDetector
// populates FlowControl for every config, so a predicate that ignored its saturationDetector
// exclusion would warn at every legacy-path startup.
func TestFlowControlConfigIgnoredWarning(t *testing.T) {
	// Not parallel because it modifies the global plugin registry.
	registerTestPlugins(t)
	RegisterFeatureGate(flowcontrol.FeatureGate, false)

	testCases := []struct {
		name        string
		configText  string
		gateEnabled bool
		wantWarn    bool
	}{
		{
			name:       "settings ignored under an explicit opt-out",
			configText: successflowControlConfigDisabledText,
			wantWarn:   true,
		},
		{
			name:       "settings ignored under the disabled default",
			configText: successFlowControlConfigNoGatesText,
			wantWarn:   true,
		},
		{
			name:       "opt-out with no flowControl section",
			configText: successFlowControlDisabledNoSectionText,
		},
		{
			name:       "opt-out with only a saturation detector",
			configText: successFlowControlDisabledSaturationDetectorText,
		},
		{
			name:        "settings honored when the gate is on",
			configText:  successFlowControlConfigText,
			gateEnabled: true,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			writer := &strings.Builder{}
			logger := logging.NewTestLoggerWithWriter(writer)

			rawConfig, _, err := LoadRawConfig([]byte(tc.configText), logger)
			require.NoError(t, err)

			handle := testutils.NewTestHandle(context.Background())
			cfg, err := InstantiateAndConfigure(rawConfig, handle, logger)
			require.NoError(t, err)

			if tc.gateEnabled {
				require.NotNil(t, cfg.FlowControlConfig, "flow control config should be built when the gate is on")
			} else {
				require.Nil(t, cfg.FlowControlConfig, "flow control config should not be built when the gate is disabled")
			}

			if tc.wantWarn {
				require.Contains(t, writer.String(), "flowControl feature gate is disabled",
					"the ignored flowControl section should be called out in the logs")
			} else {
				require.NotContains(t, writer.String(), "flowControl feature gate is disabled",
					"nothing is being ignored, so the warning should stay silent")
			}
		})
	}
}

// TestBuildDataLayerConfigEmptySourcesWarning verifies that an empty sources list
// logs a warning but does not return an error.
func TestBuildDataLayerConfigEmptySourcesWarning(t *testing.T) {
	t.Parallel()
	handle := testutils.NewTestHandle(context.Background())
	cfg, err := buildDataLayerConfig(
		&configapiv1.DataLayerConfig{Sources: []configapiv1.DataLayerSource{}},
		handle,
	)
	require.NoError(t, err)
	require.NotNil(t, cfg)
	require.Empty(t, cfg.Sources)
}

func TestBuildDataLayerConfigCrossReplicaPublishTimeout(t *testing.T) {
	t.Parallel()
	handle := testutils.NewTestHandle(context.Background())
	timeout := 3 * time.Second
	cfg, err := buildDataLayerConfig(
		&configapiv1.DataLayerConfig{
			CrossReplica: &configapiv1.CrossReplicaConfig{PublishTimeout: &metav1.Duration{Duration: timeout}},
		},
		handle,
	)
	require.NoError(t, err)
	require.Equal(t, timeout, cfg.PublishTimeout)
}

func TestBuildDataLayerConfigRejectsNonPositiveCrossReplicaPublishTimeout(t *testing.T) {
	t.Parallel()
	handle := testutils.NewTestHandle(context.Background())
	for _, timeout := range []time.Duration{0, -time.Second} {
		_, err := buildDataLayerConfig(
			&configapiv1.DataLayerConfig{
				CrossReplica: &configapiv1.CrossReplicaConfig{PublishTimeout: &metav1.Duration{Duration: timeout}},
			},
			handle,
		)
		require.ErrorContains(t, err, "crossReplica.publishTimeout must be positive")
	}
}

// --- Helpers & Mocks ---

func hasPluginType(handle fwkplugin.Handle, typeName string) bool {
	for _, p := range handle.GetAllPlugins() {
		if p.TypedName().Type == typeName {
			return true
		}
	}
	return false
}

type mockPlugin struct {
	t fwkplugin.TypedName
}

func (m *mockPlugin) TypedName() fwkplugin.TypedName { return m.t }

// Mock Scorer
type mockScorer struct{ mockPlugin }

// compile-time type assertion
var _ fwksched.Scorer = &mockScorer{}

func (m *mockScorer) Category() fwksched.ScorerCategory {
	return fwksched.Distribution
}

func (m *mockScorer) Score(context.Context, *fwksched.InferenceRequest, []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	return nil
}

// Mock Picker
type mockPicker struct{ mockPlugin }

// compile-time type assertion
var _ fwksched.Picker = &mockPicker{}

func (m *mockPicker) Pick(context.Context, []*fwksched.ScoredEndpoint) *fwksched.ProfileRunResult {
	return nil
}

// Mock Filter that removes every endpoint
type mockDrainFilter struct{ mockPlugin }

// compile-time type assertion
var _ fwksched.Filter = &mockDrainFilter{}

func (m *mockDrainFilter) Filter(context.Context, *fwksched.InferenceRequest, []fwksched.Endpoint) []fwksched.Endpoint {
	return nil
}

// Mock Filter that names a scheduling profile in its parameters
type mockProfileNameFilter struct{ mockPlugin }

func (m *mockProfileNameFilter) Filter(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	return endpoints
}

// Mock Handler
type mockHandler struct{ mockPlugin }

// compile-time type assertion
var _ fwksched.ProfileHandler = &mockHandler{}

func (m *mockHandler) Pick(context.Context, *fwksched.InferenceRequest, map[string]fwksched.SchedulerProfile,
	map[string]*fwksched.ProfileRunResult) map[string]fwksched.SchedulerProfile {
	return nil
}
func (m *mockHandler) ProcessResults(context.Context, *fwksched.InferenceRequest,
	map[string]*fwksched.ProfileRunResult) (*fwksched.SchedulingResult, error) {
	return nil, errors.New("sentinel error for mock handler")
}

// Mock Source
type mockSource struct{ mockPlugin }

// Mock SaturationDetector
type mockSaturationDetector struct{ mockPlugin }

type mockSaturationFilter struct{ mockSaturationDetector }

func (*mockSaturationFilter) Filter(context.Context, *fwksched.InferenceRequest, []fwksched.Endpoint) []fwksched.Endpoint {
	return nil
}

// compile-time type assertion
var _ fwkfc.SaturationDetector = &mockSaturationDetector{}

func (m *mockSaturationDetector) Saturation(ctx context.Context, endpoints []fwkdl.Endpoint) float64 {
	return 0.5
}

func (m *mockSource) Collect(_ context.Context, _ fwkdl.Endpoint) error {
	return nil
}

func (m *mockSource) Extractors() []string {
	return []string{}
}

// Mock Extractor: satisfies Extractor[NotificationEvent] for loader tests.
type mockExtractor struct{ mockPlugin }

func (m *mockExtractor) Extract(_ context.Context, _ fwkdl.NotificationEvent) error {
	return nil
}

// mockWithDependencies is a ProfileHandler that "uses" other plugins
type mockWithDependencies struct{ mockPlugin }
type mockWithDependenciesConfig struct {
	Dependency string  `json:"dependency" pluginRef:""`
	PointedTo  *string `json:"pointedTo" pluginRef:""`
}

// compile-time type assertion
var _ fwksched.ProfileHandler = &mockWithDependencies{}

func (m *mockWithDependencies) Pick(context.Context, *fwksched.InferenceRequest, map[string]fwksched.SchedulerProfile,
	map[string]*fwksched.ProfileRunResult) map[string]fwksched.SchedulerProfile {
	return nil
}
func (m *mockWithDependencies) ProcessResults(context.Context, *fwksched.InferenceRequest,
	map[string]*fwksched.ProfileRunResult) (*fwksched.SchedulingResult, error) {
	return nil, errors.New("sentinel error for mock handler")
}

func mockWithDependenciesConfigParser(decoder *json.Decoder, _ fwkplugin.Handle) (any, error) {
	cfg := &mockWithDependenciesConfig{}
	err := decoder.Decode(cfg)
	return cfg, err
}

// mockWithNestedDependencies is a ProfileHandler that "uses" other plugins
type mockWithNestedDependencies struct{ mockPlugin }
type mockWithNestedDependenciesConfig struct {
	Nested    MockNestedDependenciesStruct  `json:"nested"`
	NestedPtr *MockNestedDependenciesStruct `json:"nestedPtr"`
	Extras    []string                      `json:"extras" pluginRef:""`
	PointedTo *string                       `json:"pointedTo" pluginRef:""`
}
type MockNestedDependenciesStruct struct {
	Dependency string `json:"dependency" pluginRef:""`
}

// compile-time type assertion
var _ fwksched.ProfileHandler = &mockWithDependencies{}

func (m *mockWithNestedDependencies) Pick(context.Context, *fwksched.InferenceRequest, map[string]fwksched.SchedulerProfile,
	map[string]*fwksched.ProfileRunResult) map[string]fwksched.SchedulerProfile {
	return nil
}
func (m *mockWithNestedDependencies) ProcessResults(context.Context, *fwksched.InferenceRequest,
	map[string]*fwksched.ProfileRunResult) (*fwksched.SchedulingResult, error) {
	return nil, errors.New("sentinel error for mock handler")
}

func mockWithNestedDependenciesConfigParser(decoder *json.Decoder, _ fwkplugin.Handle) (any, error) {
	cfg := &mockWithNestedDependenciesConfig{}
	err := decoder.Decode(cfg)
	return cfg, err
}

// useRealFactories replaces registry entries with production factories and restores the registry
// when the test ends.
func useRealFactories(t *testing.T, factories map[string]fwkplugin.FactoryFunc) {
	t.Helper()
	for pluginType, factory := range factories {
		previousFactory, hadFactory := fwkplugin.Registry[pluginType]
		previousMetadata, hadMetadata := fwkplugin.RegistryMetadata[pluginType]
		fwkplugin.Register(pluginType, fwkplugin.StabilityBeta, factory)
		t.Cleanup(func() {
			if hadFactory {
				fwkplugin.Registry[pluginType] = previousFactory
			} else {
				delete(fwkplugin.Registry, pluginType)
			}
			if hadMetadata {
				fwkplugin.RegistryMetadata[pluginType] = previousMetadata
			} else {
				delete(fwkplugin.RegistryMetadata, pluginType)
			}
		})
	}
}

func registerTestPlugins(t *testing.T) {
	t.Helper()

	// Helper to generate simple factories.
	register := func(name string, factory fwkplugin.FactoryFunc) {
		fwkplugin.Register(name, fwkplugin.StabilityStable, factory)
	}

	mockFactory := func(tType string) fwkplugin.FactoryFunc {
		return func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
			return &mockPlugin{t: fwkplugin.TypedName{Name: name, Type: tType}}, nil
		}
	}

	// Register standard test mocks.
	register(testPluginType, mockFactory(testPluginType))

	fwkplugin.Register(testScorerType, fwkplugin.StabilityStable, func(name string, params *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		// Attempt to unmarshal to trigger errors for invalid JSON in tests.
		if params != nil {
			var p struct {
				BlockSize int `json:"blockSize"`
			}
			if err := params.Decode(&p); err != nil {
				return nil, err
			}
		}
		return &mockScorer{mockPlugin{t: fwkplugin.TypedName{Name: name, Type: testScorerType}}}, nil
	})

	fwkplugin.Register("utilization-detector", fwkplugin.StabilityStable, func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &mockSaturationDetector{mockPlugin{t: fwkplugin.TypedName{Name: name, Type: "utilization-detector"}}}, nil
	})

	fwkplugin.Register(testPickerType, fwkplugin.StabilityStable, func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &mockPicker{mockPlugin{t: fwkplugin.TypedName{Name: name, Type: testPickerType}}}, nil
	})

	fwkplugin.Register(testProfileHandler, fwkplugin.StabilityStable, func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &mockHandler{mockPlugin{t: fwkplugin.TypedName{Name: name, Type: testProfileHandler}}}, nil
	})

	fwkplugin.RegisterWithPluginDependencies(composite.MaxSaturationDetectorType, fwkplugin.StabilityStable,
		composite.MaxSaturationDetectorFactory, composite.MaxSaturationDetectorConfigParser)

	fwkplugin.Register(concurrency.ConcurrencyDetectorType, fwkplugin.StabilityStable, concurrency.ConcurrencyDetectorFactory)
	fwkplugin.RegisterWithPluginDependencies(prefixcacheaware.PluginType, fwkplugin.StabilityStable,
		prefixcacheaware.Factory, prefixcacheaware.ConfigParser)

	fwkplugin.RegisterWithPluginDependencies(testWithDependencies, fwkplugin.StabilityStable,
		func(name string, decoder *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
			rawCfg, err := mockWithDependenciesConfigParser(decoder, handle)
			if err != nil {
				return nil, err
			}
			cfg := rawCfg.(*mockWithDependenciesConfig)
			if dependency := handle.Plugin(cfg.Dependency); dependency == nil {
				return nil, fmt.Errorf("failed to find dependency %s", cfg.Dependency)
			}
			if cfg.PointedTo != nil {
				if dependency := handle.Plugin(*cfg.PointedTo); dependency == nil {
					return nil, fmt.Errorf("failed to find dependency %s", *cfg.PointedTo)
				}
			}
			return &mockWithDependencies{mockPlugin{t: fwkplugin.TypedName{Name: name, Type: testWithDependencies}}}, nil
		}, mockWithDependenciesConfigParser,
	)

	fwkplugin.RegisterWithPluginDependencies(testWithNestedDependencies, fwkplugin.StabilityStable,
		func(name string, decoder *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
			rawCfg, err := mockWithNestedDependenciesConfigParser(decoder, handle)
			if err != nil {
				return nil, err
			}
			cfg := rawCfg.(*mockWithNestedDependenciesConfig)
			if dependency := handle.Plugin(cfg.Nested.Dependency); dependency == nil {
				return nil, fmt.Errorf("failed to find dependency %s", cfg.Nested.Dependency)
			}
			for _, pluginName := range cfg.Extras {
				if dependency := handle.Plugin(pluginName); dependency == nil {
					return nil, fmt.Errorf("failed to find dependency %s", pluginName)
				}
			}
			if cfg.NestedPtr != nil {
				if dependency := handle.Plugin(cfg.NestedPtr.Dependency); dependency == nil {
					return nil, fmt.Errorf("failed to find dependency %s", cfg.NestedPtr.Dependency)
				}
			}
			if cfg.PointedTo != nil {
				if dependency := handle.Plugin(*cfg.PointedTo); dependency == nil {
					return nil, fmt.Errorf("failed to find dependency %s", *cfg.PointedTo)
				}
			}
			return &mockWithNestedDependencies{mockPlugin{t: fwkplugin.TypedName{Name: name, Type: testWithNestedDependencies}}}, nil
		}, mockWithNestedDependenciesConfigParser,
	)

	fwkplugin.Register(testProfileNameFilterType, fwkplugin.StabilityStable, func(name string, params *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
		var p struct {
			ProfileName string `json:"profileName"`
		}
		if params != nil {
			if err := params.Decode(&p); err != nil {
				return nil, err
			}
		}
		if err := fwkplugin.ValidateProfileName(handle, p.ProfileName); err != nil {
			return nil, err
		}
		return &mockProfileNameFilter{mockPlugin{t: fwkplugin.TypedName{Name: name, Type: testProfileNameFilterType}}}, nil
	})

	fwkplugin.Register(testSourceType, fwkplugin.StabilityStable, func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &mockSource{mockPlugin{t: fwkplugin.TypedName{Name: name, Type: testSourceType}}}, nil
	})

	fwkplugin.Register(testExtractorType, fwkplugin.StabilityStable, func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &mockExtractor{mockPlugin{t: fwkplugin.TypedName{Name: name, Type: testExtractorType}}}, nil
	})

	fwkplugin.Register(globalstrict.GlobalStrictFairnessPolicyType, fwkplugin.StabilityStable, func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &fwkfcmocks.MockFairnessPolicy{
			TypedNameV: fwkplugin.TypedName{Name: name, Type: globalstrict.GlobalStrictFairnessPolicyType},
		}, nil
	})
	fwkplugin.Register(fcfs.FCFSOrderingPolicyType, fwkplugin.StabilityStable, func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &fwkfcmocks.MockOrderingPolicy{
			TypedNameV: fwkplugin.TypedName{Name: name, Type: fcfs.FCFSOrderingPolicyType},
		}, nil
	})

	// Ensure system defaults are registered too.
	fwkplugin.Register(maxscore.MaxScorePickerType, fwkplugin.StabilityStable, maxscore.MaxScorePickerFactory)
	fwkplugin.Register(single.SingleProfileHandlerType, fwkplugin.StabilityStable, single.SingleProfileHandlerFactory)
	fwkplugin.Register(openai.OpenAIParserType, fwkplugin.StabilityStable, openai.OpenAIParserPluginFactory)
	fwkplugin.Register(vertexai.VertexAIParserType, fwkplugin.StabilityStable, vertexai.VertexAIParserPluginFactory)
	fwkplugin.Register(anthropic.AnthropicParserType, fwkplugin.StabilityStable, anthropic.AnthropicParserPluginFactory)
	fwkplugin.Register(vllmhttp.VllmHTTPParserType, fwkplugin.StabilityStable, vllmhttp.VllmHTTPParserPluginFactory)
	fwkplugin.Register(systemone.SystemOneParserType, fwkplugin.StabilityStable, systemone.SystemOneParserPluginFactory)
	fwkplugin.Register(passthrough.PassthroughParserType, fwkplugin.StabilityBeta, passthrough.PassthroughParserPluginFactory)
	fwkplugin.Register(usagelimits.StaticUsageLimitPolicyType, fwkplugin.StabilityStable, usagelimits.StaticPolicyFactory)
	fwkplugin.Register(bandselection.StrictBandSelectionPolicyType, fwkplugin.StabilityStable, bandselection.StrictPolicyFactory)
	fwkplugin.Register(prefix.PrefixCacheScorerPluginType, fwkplugin.StabilityStable, prefix.PrefixCachePluginFactory)
	fwkplugin.Register(reqdataprodprefix.ApproxPrefixCachePluginType, fwkplugin.StabilityStable, reqdataprodprefix.ApproxPrefixCacheFactory)
	// Datalayer plugins are now defaults; register their real factories.
	fwkplugin.Register(sourcemetrics.MetricsDataSourceType, fwkplugin.StabilityStable, sourcemetrics.MetricsDataSourceFactory)
	fwkplugin.Register(extractormetrics.MetricsExtractorType, fwkplugin.StabilityStable, extractormetrics.CoreMetricsExtractorFactory)
}

func TestValidateSaturationDetector(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		cfg     *configapiv1.EndpointPickerConfig
		wantErr bool
	}{
		{
			name:    "Nil config",
			cfg:     &configapiv1.EndpointPickerConfig{}, // SaturationDetector is nil
			wantErr: false,
		},
		{
			name: "Nil SaturationDetector",
			cfg: &configapiv1.EndpointPickerConfig{
				FlowControl: &configapiv1.FlowControlConfig{
					SaturationDetector: nil,
				},
			},
			wantErr: false,
		},
		{
			name: "Empty PluginRef",
			cfg: &configapiv1.EndpointPickerConfig{
				FlowControl: &configapiv1.FlowControlConfig{
					SaturationDetector: &configapiv1.SaturationDetectorConfig{
						PluginRef: "",
					},
				},
			},
			wantErr: true,
		},
		{
			name: "Valid PluginRef",
			cfg: &configapiv1.EndpointPickerConfig{
				Plugins: []configapiv1.PluginSpec{
					{Name: "valid-plugin", Type: "valid-type"},
				},
				FlowControl: &configapiv1.FlowControlConfig{
					SaturationDetector: &configapiv1.SaturationDetectorConfig{
						PluginRef: "valid-plugin",
					},
				},
			},
			wantErr: false,
		},
		{
			name: "Invalid PluginRef",
			cfg: &configapiv1.EndpointPickerConfig{
				Plugins: []configapiv1.PluginSpec{
					{Name: "other-plugin", Type: "valid-type"},
				},
				FlowControl: &configapiv1.FlowControlConfig{
					SaturationDetector: &configapiv1.SaturationDetectorConfig{
						PluginRef: "valid-plugin",
					},
				},
			},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			err := validateSaturationDetector(tc.cfg)
			if tc.wantErr {
				require.Error(t, err)
			} else {
				require.NoError(t, err)
			}
		})
	}
}

func TestEnsureSaturationDetector(t *testing.T) {
	t.Parallel()

	t.Run("Plugin in allPlugins", func(t *testing.T) {
		cfg := &configapiv1.EndpointPickerConfig{
			FlowControl: &configapiv1.FlowControlConfig{
				SaturationDetector: &configapiv1.SaturationDetectorConfig{
					PluginRef: "existing-plugin",
				},
			},
		}
		handle := testutils.NewTestHandle(context.Background())
		allPlugins := map[string]fwkplugin.Plugin{
			"existing-plugin": &mockSaturationDetector{},
		}

		err := ensureSaturationDetector(cfg, handle, allPlugins)
		require.NoError(t, err)
		require.Equal(t, "existing-plugin", cfg.FlowControl.SaturationDetector.PluginRef)
	})

	t.Run("Empty PluginRef in allPlugins", func(t *testing.T) {
		cfg := &configapiv1.EndpointPickerConfig{
			FlowControl: &configapiv1.FlowControlConfig{
				SaturationDetector: &configapiv1.SaturationDetectorConfig{
					PluginRef: "",
				},
			},
		}
		handle := testutils.NewTestHandle(context.Background())
		allPlugins := map[string]fwkplugin.Plugin{
			"utilization-detector": &mockSaturationDetector{},
		}

		err := ensureSaturationDetector(cfg, handle, allPlugins)
		require.NoError(t, err)
		require.Equal(t, "utilization-detector", cfg.FlowControl.SaturationDetector.PluginRef)
	})
}

// TestFilterExecutionOrderFromYAML verifies that the Plugins slice in a
// SchedulingProfile preserves YAML declaration order after deserialization.
// This is critical for chained filter patterns like the two-gate prefix cache
// affinity pattern where filter execution order matters.
func TestFilterExecutionOrderFromYAML(t *testing.T) {
	t.Parallel()

	logger := logging.NewTestLogger()

	rawConfig, _, err := LoadRawConfig([]byte(successFilterOrderConfigText), logger)
	require.NoError(t, err, "LoadRawConfig should succeed")

	require.Len(t, rawConfig.SchedulingProfiles, 1)
	plugins := rawConfig.SchedulingProfiles[0].Plugins

	// Verify the pluginRef order matches YAML declaration order.
	pluginRefs := make([]string, 0, len(plugins))
	for _, p := range plugins {
		pluginRefs = append(pluginRefs, p.PluginRef)
	}
	require.Equal(t, []string{"filter-A", "filter-B", "filter-C", "scorer-X", "scorer-Y", "maxScorePicker"}, pluginRefs,
		"Plugins slice must preserve YAML declaration order")
}

func TestFilterMetricsCarryConfiguredProfileName(t *testing.T) {
	registerTestPlugins(t)
	fwkplugin.Register(testDrainFilterType, fwkplugin.StabilityStable, func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &mockDrainFilter{mockPlugin{t: fwkplugin.TypedName{Name: name, Type: testDrainFilterType}}}, nil
	})
	metrics.Register()
	metrics.Reset()
	t.Cleanup(metrics.Reset)

	const text = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: drain
  type: test-drain-filter
- type: max-score-picker
schedulingProfiles:
- name: decode
  plugins:
  - pluginRef: drain
  - pluginRef: max-score-picker
`
	logger := logging.NewTestLogger()
	rawConfig, _, err := LoadRawConfig([]byte(text), logger)
	require.NoError(t, err)
	cfg, err := InstantiateAndConfigure(rawConfig, testutils.NewTestHandle(context.Background()), logger)
	require.NoError(t, err)

	endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, &fwkdl.Metrics{}, nil)
	_, err = scheduling.NewSchedulerWithConfig(cfg.SchedulerConfig).Schedule(context.Background(),
		&fwksched.InferenceRequest{RequestID: "req"}, []fwksched.Endpoint{endpoint})
	require.Error(t, err, "the drain filter removes the only endpoint")

	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	var profiles []string
	for _, family := range families {
		if family.GetName() != "llm_d_epp_scheduler_filter_eliminated_total" {
			continue
		}
		for _, metric := range family.GetMetric() {
			for _, label := range metric.GetLabel() {
				if label.GetName() == "profile" {
					profiles = append(profiles, label.GetValue())
				}
			}
		}
	}
	require.Equal(t, []string{"decode"}, profiles)
}

func TestAllowExperimentalPluginsFlag(t *testing.T) {
	// Not parallel because it modifies global plugin registry.
	registerTestPlugins(t)

	const alphaPluginType = "test-alpha-plugin"
	fwkplugin.Register(alphaPluginType, fwkplugin.StabilityAlpha, func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &mockPlugin{t: fwkplugin.TypedName{Name: name, Type: alphaPluginType}}, nil
	})
	fwkplugin.Register(single.SingleProfileHandlerType, fwkplugin.StabilityStable, single.SingleProfileHandlerFactory)
	fwkplugin.Register("utilization-detector", fwkplugin.StabilityStable, func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &mockSaturationDetector{mockPlugin{t: fwkplugin.TypedName{Name: name, Type: "utilization-detector"}}}, nil
	})

	handle := testutils.NewTestHandle(context.Background())
	logger := logging.NewTestLogger()

	rawConfig := &configapiv1.EndpointPickerConfig{
		Plugins: []configapiv1.PluginSpec{
			{Name: "alpha-inst", Type: alphaPluginType},
			{Name: "ph", Type: single.SingleProfileHandlerType},
			{Name: "sat", Type: "utilization-detector"},
		},
		SchedulingProfiles: []configapiv1.SchedulingProfile{
			{Name: "default"},
		},
		FlowControl: &configapiv1.FlowControlConfig{
			SaturationDetector: &configapiv1.SaturationDetectorConfig{PluginRef: "sat"},
		},
	}

	_, err := InstantiateAndConfigure(rawConfig, handle, logger)
	require.NoError(t, err)

	// 1. Without flag enabled (allowExperimentalPlugins = false) -> should fail
	err = fwkplugin.ValidatePluginStability(handle, false)
	require.Error(t, err)
	require.Contains(t, err.Error(), "has Alpha stability level, but command line flag --allow-experimental-plugins is not set")

	// 2. With flag enabled (allowExperimentalPlugins = true) -> should succeed
	err = fwkplugin.ValidatePluginStability(handle, true)
	require.NoError(t, err)
}

func TestInstantiatePluginsDeprecationWarning(t *testing.T) {
	// Not parallel because it modifies global plugin registry.
	const (
		deprecatedType = "test-deprecated-plugin"
		activeType     = "test-active-plugin"
	)
	t.Cleanup(func() {
		delete(fwkplugin.Registry, deprecatedType)
		delete(fwkplugin.RegistryMetadata, deprecatedType)
		delete(fwkplugin.Registry, activeType)
		delete(fwkplugin.RegistryMetadata, activeType)
	})
	fwkplugin.RegisterDeprecated(deprecatedType, fwkplugin.StabilityBeta,
		func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
			return &mockPlugin{t: fwkplugin.TypedName{Name: name, Type: deprecatedType}}, nil
		}, "v1.1.0", "v1.3.0", activeType)
	fwkplugin.Register(activeType, fwkplugin.StabilityBeta,
		func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
			return &mockPlugin{t: fwkplugin.TypedName{Name: name, Type: activeType}}, nil
		})

	t.Run("deprecated plugin logs replacement and versions", func(t *testing.T) {
		writer := &strings.Builder{}
		logger := logging.NewTestLoggerWithWriter(writer)
		handle := testutils.NewTestHandle(context.Background())

		err := instantiatePlugins([]configapiv1.PluginSpec{{Name: "old-inst", Type: deprecatedType}}, handle, logger)
		require.NoError(t, err)

		logged := writer.String()
		require.Contains(t, logged, "DEPRECATION warning: plugin is deprecated")
		require.Contains(t, logged, deprecatedType)
		require.Contains(t, logged, activeType)
		require.Contains(t, logged, "v1.1.0")
		require.Contains(t, logged, "v1.3.0")
	})

	t.Run("non-deprecated plugin logs no deprecation warning", func(t *testing.T) {
		writer := &strings.Builder{}
		logger := logging.NewTestLoggerWithWriter(writer)
		handle := testutils.NewTestHandle(context.Background())

		err := instantiatePlugins([]configapiv1.PluginSpec{{Name: "new-inst", Type: activeType}}, handle, logger)
		require.NoError(t, err)
		require.NotContains(t, writer.String(), "DEPRECATION")
	})
}

func TestLoadTrustedCallerAuth_Success(t *testing.T) {
	registerTestPlugins(t)
	RegisterFeatureGate(testFeatureGate, true)
	RegisterFeatureGate(flowcontrol.FeatureGate, false)

	const (
		keyOne  = "test-epp-trusted-caller-key-0001"
		keyTwo  = "test-epp-trusted-caller-key-0002"
		fileKey = "test-epp-trusted-caller-file-001"
	)
	t.Setenv("TEST_EPP_TRUSTED_CALLER_SECRET", keyOne+"\n"+keyTwo+"\n")
	secretFile := filepath.Join(t.TempDir(), "secret")
	require.NoError(t, os.WriteFile(secretFile, []byte(fileKey+"\n"), 0o600))

	tests := []struct {
		name         string
		configSuffix string
		wantSkew     time.Duration
		verifyKey    []byte
	}{
		{
			name:         "secret_env_default_skew",
			configSuffix: "\nrequestHandler:\n  trustedCallerAuth:\n    secretEnv: TEST_EPP_TRUSTED_CALLER_SECRET\n",
			wantSkew:     reqcommon.DefaultTrustedCallerAuthMaxSkew,
			verifyKey:    []byte(keyTwo),
		},
		{
			name:         "secret_env_custom_skew_with_reject",
			configSuffix: "\nrequestHandler:\n  bodyFieldsSanitizationPolicy: reject\n  trustedCallerAuth:\n    secretEnv: TEST_EPP_TRUSTED_CALLER_SECRET\n    maxClockSkew: 30s\n",
			wantSkew:     30 * time.Second,
			verifyKey:    []byte(keyOne),
		},
		{
			name:         "secret_file",
			configSuffix: "\nrequestHandler:\n  trustedCallerAuth:\n    secretFile: " + secretFile + "\n    maxClockSkew: 90s\n",
			wantSkew:     90 * time.Second,
			verifyKey:    []byte(fileKey),
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			logger := logging.NewTestLogger()
			rawCfg, _, err := LoadRawConfig([]byte(successSchedulerConfigText+tc.configSuffix), logger)
			require.NoError(t, err)

			handle := testutils.NewTestHandle(t.Context())
			cfg, err := InstantiateAndConfigure(rawCfg, handle, logger)
			require.NoError(t, err)
			require.NotNil(t, cfg.TrustedCallerAuth)
			require.Equal(t, tc.wantSkew, cfg.TrustedCallerAuth.MaxClockSkew())

			signer, err := reqcommon.NewTrustedCallerAuth([][]byte{tc.verifyKey}, tc.wantSkew)
			require.NoError(t, err)
			now := time.Unix(1764878400, 0)
			sig := signer.SignAt("decode", now, []byte(`{"model":"m"}`))
			require.NoError(t, cfg.TrustedCallerAuth.VerifyAt(sig, "decode", []byte(`{"model":"m"}`), now))
		})
	}
}

func TestLoadTrustedCallerAuth_Errors(t *testing.T) {
	registerTestPlugins(t)
	RegisterFeatureGate(testFeatureGate, true)
	RegisterFeatureGate(flowcontrol.FeatureGate, false)

	const validKey = "test-epp-trusted-caller-valid-01"
	t.Setenv("TEST_EPP_TRUSTED_CALLER_VALID", validKey)
	t.Setenv("TEST_EPP_TRUSTED_CALLER_EMPTY", "   \n")
	t.Setenv("TEST_EPP_TRUSTED_CALLER_SHORT", "too-short")
	tmpDir := t.TempDir()
	validFile := filepath.Join(tmpDir, "valid-secret")
	require.NoError(t, os.WriteFile(validFile, []byte(validKey+"\n"), 0o600))
	emptyFile := filepath.Join(tmpDir, "empty-secret")
	require.NoError(t, os.WriteFile(emptyFile, []byte("\n"), 0o600))
	missingFile := filepath.Join(tmpDir, "missing-secret")

	tests := []struct {
		name         string
		configSuffix string
		wantErr      string
	}{
		{
			name:         "neither_secret_env_nor_secret_file",
			configSuffix: "\nrequestHandler:\n  trustedCallerAuth: {}\n",
			wantErr:      "requires secretEnv or secretFile",
		},
		{
			name:         "both_secret_env_and_secret_file",
			configSuffix: "\nrequestHandler:\n  trustedCallerAuth:\n    secretEnv: TEST_EPP_TRUSTED_CALLER_VALID\n    secretFile: " + validFile + "\n",
			wantErr:      "mutually exclusive",
		},
		{
			name:         "combined_with_trust_caller_policy",
			configSuffix: "\nrequestHandler:\n  bodyFieldsSanitizationPolicy: trustCaller\n  trustedCallerAuth:\n    secretEnv: TEST_EPP_TRUSTED_CALLER_VALID\n",
			wantErr:      "cannot be combined with bodyFieldsSanitizationPolicy: trustCaller",
		},
		{
			name:         "zero_max_clock_skew",
			configSuffix: "\nrequestHandler:\n  trustedCallerAuth:\n    secretEnv: TEST_EPP_TRUSTED_CALLER_VALID\n    maxClockSkew: 0s\n",
			wantErr:      "maxClockSkew must be at least",
		},
		{
			name:         "sub_second_max_clock_skew",
			configSuffix: "\nrequestHandler:\n  trustedCallerAuth:\n    secretEnv: TEST_EPP_TRUSTED_CALLER_VALID\n    maxClockSkew: 500ms\n",
			wantErr:      "maxClockSkew must be at least",
		},
		{
			name:         "unset_secret_env",
			configSuffix: "\nrequestHandler:\n  trustedCallerAuth:\n    secretEnv: TEST_EPP_TRUSTED_CALLER_UNSET_4824\n",
			wantErr:      "is not set",
		},
		{
			name:         "empty_secret_env",
			configSuffix: "\nrequestHandler:\n  trustedCallerAuth:\n    secretEnv: TEST_EPP_TRUSTED_CALLER_EMPTY\n",
			wantErr:      "secret is empty",
		},
		{
			name:         "short_secret_env",
			configSuffix: "\nrequestHandler:\n  trustedCallerAuth:\n    secretEnv: TEST_EPP_TRUSTED_CALLER_SHORT\n",
			wantErr:      "at least 32 bytes",
		},
		{
			name:         "missing_secret_file",
			configSuffix: "\nrequestHandler:\n  trustedCallerAuth:\n    secretFile: " + missingFile + "\n",
			wantErr:      "read trusted caller auth secret file",
		},
		{
			name:         "empty_secret_file",
			configSuffix: "\nrequestHandler:\n  trustedCallerAuth:\n    secretFile: " + emptyFile + "\n",
			wantErr:      "secret is empty",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			logger := logging.NewTestLogger()
			rawCfg, _, err := LoadRawConfig([]byte(successSchedulerConfigText+tc.configSuffix), logger)
			require.NoError(t, err)

			handle := testutils.NewTestHandle(t.Context())
			_, err = InstantiateAndConfigure(rawCfg, handle, logger)
			require.ErrorContains(t, err, tc.wantErr)
		})
	}
}

func TestProjectedAdmissionConfig(t *testing.T) {
	useRealInFlightLoadPlugins(t)
	RegisterFeatureGate(flowcontrol.FeatureGate, false)
	const configText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: load
  type: inflight-load-producer
- name: guard
  type: concurrency-detector
  parameters:
    projectedAdmission: true
    inFlightLoadProducerName: load
    concurrencyMode: hybrid
    maxConcurrency: 16
    maxTokenConcurrency: 1000000
- name: pick
  type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: guard
  - pluginRef: pick
featureGates:
- flowControl
flowControl:
  saturationDetector:
    pluginRef: guard
`
	for _, tc := range []struct{ name, from, to, want string }{
		{"enabled", "", "", ""},
		{"disabled_gate", "- flowControl", "- flowControl=false", "projected admission requires flowControl"},
		{"wrong_mode", "concurrencyMode: hybrid", "concurrencyMode: requests", "requires uniform hybrid capacity"},
		{"wrong_producer", "inFlightLoadProducerName: load", "inFlightLoadProducerName: pick", "requires an explicit inflight-load-producer"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			logger := logging.NewTestLogger()
			raw, _, err := LoadRawConfig([]byte(strings.Replace(configText, tc.from, tc.to, 1)), logger)
			require.NoError(t, err)
			_, err = InstantiateAndConfigure(raw, testutils.NewTestHandle(t.Context()), logger)
			if tc.want == "" {
				require.NoError(t, err)
				return
			}
			require.ErrorContains(t, err, tc.want)
		})
	}
}
