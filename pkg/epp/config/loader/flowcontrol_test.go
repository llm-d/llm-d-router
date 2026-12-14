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
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/utils/ptr"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/controller"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/registry"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/bandselection"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/globalstrict"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/roundrobin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/ordering/edf"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/ordering/fcfs"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/usagelimits"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

func newFlowControlTestHandle(t *testing.T) fwkplugin.Handle {
	t.Helper()
	handle := testutils.NewTestHandle(t.Context())
	handle.AddPlugin(globalstrict.GlobalStrictFairnessPolicyType, &fwkfcmocks.MockFairnessPolicy{
		TypedNameV: fwkplugin.TypedName{
			Type: globalstrict.GlobalStrictFairnessPolicyType,
			Name: globalstrict.GlobalStrictFairnessPolicyType,
		},
	})
	handle.AddPlugin(roundrobin.RoundRobinFairnessPolicyType, &fwkfcmocks.MockFairnessPolicy{
		TypedNameV: fwkplugin.TypedName{
			Type: roundrobin.RoundRobinFairnessPolicyType,
			Name: roundrobin.RoundRobinFairnessPolicyType,
		},
	})
	handle.AddPlugin(fcfs.FCFSOrderingPolicyType, &fwkfcmocks.MockOrderingPolicy{
		TypedNameV: fwkplugin.TypedName{
			Type: fcfs.FCFSOrderingPolicyType,
			Name: fcfs.FCFSOrderingPolicyType,
		},
	})
	handle.AddPlugin(edf.EDFOrderingPolicyType, &fwkfcmocks.MockOrderingPolicy{
		TypedNameV: fwkplugin.TypedName{
			Type: edf.EDFOrderingPolicyType,
			Name: edf.EDFOrderingPolicyType,
		},
	})
	handle.AddPlugin(usagelimits.StaticUsageLimitPolicyType, usagelimits.DefaultPolicy())
	handle.AddPlugin(bandselection.StrictBandSelectionPolicyType, bandselection.DefaultPolicy())
	return handle
}

func TestBuildRegistryConfig(t *testing.T) {
	t.Parallel()
	handle := newFlowControlTestHandle(t)
	defaults, err := buildPriorityBandPolicyDefaults(handle)
	require.NoError(t, err)

	testCases := []struct {
		name        string
		apiConfig   *configapiv1.FlowControlConfig
		assertion   func(*testing.T, *registry.Config)
		expectedErr string
	}{
		// --- Happy Paths ---
		{
			name: "ShouldSucceed_WithFullConfiguration",
			apiConfig: &configapiv1.FlowControlConfig{
				MaxBytes: ptr.To(resource.MustParse("100")),
				PriorityBands: []configapiv1.PriorityBandConfig{
					{
						Priority: 1,
						MaxBytes: ptr.To(resource.MustParse("50")),
					},
				},
				DefaultPriorityBand: &configapiv1.PriorityBandConfig{
					MaxBytes: ptr.To(resource.MustParse("10")),
				},
			},
			assertion: func(t *testing.T, cfg *registry.Config) {
				assert.Equal(t, uint64(100), cfg.MaxBytes, "Global MaxBytes should be correctly translated")

				// Verify Explicit Band
				require.Contains(t, cfg.PriorityBands, 1, "Configured priority band should be present")
				assert.Equal(t, uint64(50), cfg.PriorityBands[1].MaxBytes, "Band MaxBytes should be correctly translated")

				// Verify Default Template
				require.NotNil(t, cfg.DefaultPriorityBand, "DefaultPriorityBand should be configured")
				assert.Equal(t, uint64(10), cfg.DefaultPriorityBand.MaxBytes,
					"DefaultPriorityBand template MaxBytes should be translated")
			},
		},
		{
			name: "ShouldResolveBandRequestTTLs",
			apiConfig: &configapiv1.FlowControlConfig{
				DefaultPriorityBand: &configapiv1.PriorityBandConfig{
					DefaultRequestTTL: &metav1.Duration{Duration: 10 * time.Second},
				},
				DefaultNegativePriorityBand: &configapiv1.PriorityBandConfig{
					DefaultRequestTTL: &metav1.Duration{Duration: 20 * time.Second},
				},
				PriorityBands: []configapiv1.PriorityBandConfig{
					{Priority: 1},
					{Priority: 2, DefaultRequestTTL: &metav1.Duration{}},
					{Priority: 3, DefaultRequestTTL: &metav1.Duration{Duration: 5 * time.Second}},
				},
			},
			assertion: func(t *testing.T, cfg *registry.Config) {
				assert.Nil(t, cfg.PriorityBands[1].DefaultRequestTTL)
				require.NotNil(t, cfg.PriorityBands[2].DefaultRequestTTL)
				assert.Zero(t, *cfg.PriorityBands[2].DefaultRequestTTL)
				require.NotNil(t, cfg.PriorityBands[3].DefaultRequestTTL)
				assert.Equal(t, 5*time.Second, *cfg.PriorityBands[3].DefaultRequestTTL)
				require.NotNil(t, cfg.DefaultPriorityBand.DefaultRequestTTL)
				assert.Equal(t, 10*time.Second, *cfg.DefaultPriorityBand.DefaultRequestTTL)
				require.NotNil(t, cfg.DefaultNegativePriorityBand.DefaultRequestTTL)
				assert.Equal(t, 20*time.Second, *cfg.DefaultNegativePriorityBand.DefaultRequestTTL)
			},
		},
		{
			name: "ShouldSucceed_WithKubernetesQuantityFormat",
			apiConfig: &configapiv1.FlowControlConfig{
				MaxBytes: ptr.To(resource.MustParse("1Gi")),
				PriorityBands: []configapiv1.PriorityBandConfig{
					{
						Priority: 1,
						MaxBytes: ptr.To(resource.MustParse("500Mi")),
					},
				},
			},
			assertion: func(t *testing.T, cfg *registry.Config) {
				assert.Equal(t, uint64(1073741824), cfg.MaxBytes,
					"1Gi should be correctly parsed as 1073741824 bytes")
				require.Contains(t, cfg.PriorityBands, 1)
				assert.Equal(t, uint64(524288000), cfg.PriorityBands[1].MaxBytes,
					"500Mi should be correctly parsed as 524288000 bytes")
			},
		},
		{
			name: "ShouldSucceed_WithPolicyReferences",
			apiConfig: &configapiv1.FlowControlConfig{
				PriorityBands: []configapiv1.PriorityBandConfig{
					{
						Priority:          1,
						OrderingPolicyRef: edf.EDFOrderingPolicyType,
						FairnessPolicyRef: roundrobin.RoundRobinFairnessPolicyType,
					},
				},
			},
			assertion: func(t *testing.T, cfg *registry.Config) {
				require.Contains(t, cfg.PriorityBands, 1, "Configured priority band should be present")
				band := cfg.PriorityBands[1]
				assert.Equal(t, edf.EDFOrderingPolicyType, band.OrderingPolicy.TypedName().Name,
					"OrderingPolicy should be correctly translated")
				assert.Equal(t, roundrobin.RoundRobinFairnessPolicyType, band.FairnessPolicy.TypedName().Name,
					"FairnessPolicy should be correctly translated")
			},
		},
		{
			name:      "ShouldSucceed_WithNilConfig_AndApplySystemDefaults",
			apiConfig: nil,
			assertion: func(t *testing.T, cfg *registry.Config) {
				assert.Equal(t, uint64(0), cfg.MaxBytes, "Default global limit should be 0 (unlimited)")
				assert.Equal(t, uint64(0), cfg.MaxRequests, "Default global request limit should be 0 (unlimited)")
				require.NotNil(t, cfg.DefaultPriorityBand,
					"Default priority band template should be initialized automatically")
				assert.Equal(t, uint64(1_000_000_000) /* registry default: 1 GB */, cfg.DefaultPriorityBand.MaxBytes,
					"Default template should use system default capacity")
				assert.Equal(t, uint64(5000) /* registry default */, cfg.DefaultPriorityBand.MaxRequests,
					"Default template should use the system default request-count capacity")
			},
		},

		// --- Defaulting Logic (Nil vs Zero) ---
		{
			name: "ShouldApplyDefault_WhenBandMaxBytesIsNil",
			apiConfig: &configapiv1.FlowControlConfig{
				PriorityBands: []configapiv1.PriorityBandConfig{
					{
						Priority: 1,
						// MaxBytes and MaxRequests omitted
					},
				},
			},
			assertion: func(t *testing.T, cfg *registry.Config) {
				require.Contains(t, cfg.PriorityBands, 1)
				assert.Equal(t, uint64(1_000_000_000) /* registry default: 1 GB */, cfg.PriorityBands[1].MaxBytes,
					"Omitted MaxBytes (nil) should result in system default capacity (1GB)")
			},
		},
		{
			name: "ShouldApplyDefault_WhenBandMaxBytesIsZero",
			apiConfig: &configapiv1.FlowControlConfig{
				PriorityBands: []configapiv1.PriorityBandConfig{
					{
						Priority: 1,
						MaxBytes: ptr.To(resource.MustParse("0")), // Explicitly zero,
					},
				},
			},
			assertion: func(t *testing.T, cfg *registry.Config) {
				require.Contains(t, cfg.PriorityBands, 1)
				assert.Equal(t, uint64(1_000_000_000) /* registry default: 1 GB */, cfg.PriorityBands[1].MaxBytes,
					"Explicit MaxBytes (0) should be treated as 'Use Default' (1GB)")
			},
		},
		{
			name: "ShouldApplyDefault_WhenDefaultPriorityBandMaxBytesIsZero",
			apiConfig: &configapiv1.FlowControlConfig{
				DefaultPriorityBand: &configapiv1.PriorityBandConfig{
					MaxBytes: ptr.To(resource.MustParse("0")), // Explicitly zero,
				},
			},
			assertion: func(t *testing.T, cfg *registry.Config) {
				require.NotNil(t, cfg.DefaultPriorityBand)
				assert.Equal(t, uint64(1_000_000_000) /* registry default: 1 GB */, cfg.DefaultPriorityBand.MaxBytes,
					"Explicit 0 in DefaultPriorityBand template should be treated as 'Use Default'")
			},
		},
		{
			name: "ShouldApplyDefault_WhenBandMaxRequestsIsNilOrZero",
			apiConfig: &configapiv1.FlowControlConfig{
				PriorityBands: []configapiv1.PriorityBandConfig{
					{
						Priority: 1,
						// MaxRequests omitted
					},
					{
						Priority:    2,
						MaxRequests: ptr.To(resource.MustParse("0")), // Explicitly zero
					},
					{
						Priority:    3,
						MaxRequests: ptr.To(resource.MustParse("250")),
					},
				},
			},
			assertion: func(t *testing.T, cfg *registry.Config) {
				require.Contains(t, cfg.PriorityBands, 1)
				assert.Equal(t, uint64(5000) /* registry default */, cfg.PriorityBands[1].MaxRequests,
					"Omitted MaxRequests (nil) should result in the system default (5000)")
				require.Contains(t, cfg.PriorityBands, 2)
				assert.Equal(t, uint64(5000) /* registry default */, cfg.PriorityBands[2].MaxRequests,
					"Explicit MaxRequests (0) should be treated as 'Use Default' (5000)")
				require.Contains(t, cfg.PriorityBands, 3)
				assert.Equal(t, uint64(250), cfg.PriorityBands[3].MaxRequests,
					"Explicit MaxRequests should be preserved")
			},
		},
		{
			name: "ShouldApplyDefault_WhenNegativeBandTemplateMaxRequestsIsZero",
			apiConfig: &configapiv1.FlowControlConfig{
				DefaultNegativePriorityBand: &configapiv1.PriorityBandConfig{
					MaxRequests: ptr.To(resource.MustParse("0")), // Explicitly zero
				},
			},
			assertion: func(t *testing.T, cfg *registry.Config) {
				require.NotNil(t, cfg.DefaultNegativePriorityBand)
				assert.Equal(t, uint64(5000) /* registry default */, cfg.DefaultNegativePriorityBand.MaxRequests,
					"Explicit 0 in the negative band template should be treated as 'Use Default', not zero capacity")
			},
		},

		// --- Validation Errors ---
		{
			name: "ShouldError_WithNegativePriorityBandRequestTTL",
			apiConfig: &configapiv1.FlowControlConfig{
				PriorityBands: []configapiv1.PriorityBandConfig{
					{Priority: 1, DefaultRequestTTL: &metav1.Duration{Duration: -time.Second}},
				},
			},
			expectedErr: "defaultRequestTTL cannot be negative",
		},
		{
			name: "ShouldError_WithNegativeGlobalMaxBytes",
			apiConfig: &configapiv1.FlowControlConfig{
				MaxBytes: ptr.To(resource.MustParse("-1")),
			},
			expectedErr: "global MaxBytes must be non-negative",
		},
		{
			name: "ShouldError_WithNegativePriorityBandMaxBytes",
			apiConfig: &configapiv1.FlowControlConfig{
				PriorityBands: []configapiv1.PriorityBandConfig{
					{
						Priority: 1,
						MaxBytes: ptr.To(resource.MustParse("-100")),
					},
				},
			},
			expectedErr: "priority band 1 MaxBytes must be non-negative",
		},
		{
			name: "ShouldError_WithNegativeDefaultPriorityBandMaxBytes",
			apiConfig: &configapiv1.FlowControlConfig{
				DefaultPriorityBand: &configapiv1.PriorityBandConfig{
					MaxBytes: ptr.To(resource.MustParse("-5")),
				},
			},
			expectedErr: "default priority band MaxBytes must be non-negative",
		},

		// --- MaxRequests: Happy Paths ---
		{
			name: "ShouldSucceed_WithMaxBytesAndMaxRequests",
			apiConfig: &configapiv1.FlowControlConfig{
				MaxBytes:    ptr.To(resource.MustParse("1Gi")),
				MaxRequests: ptr.To(resource.MustParse("5000")),
				PriorityBands: []configapiv1.PriorityBandConfig{
					{
						Priority:    100,
						MaxBytes:    ptr.To(resource.MustParse("1Gi")),
						MaxRequests: ptr.To(resource.MustParse("5000")),
					},
				},
			},
			assertion: func(t *testing.T, cfg *registry.Config) {
				assert.Equal(t, uint64(1073741824), cfg.MaxBytes, "Global MaxBytes should be 1Gi")
				assert.Equal(t, uint64(5000), cfg.MaxRequests, "Global MaxRequests should be 5000")

				require.Contains(t, cfg.PriorityBands, 100, "Priority band 100 should be present")
				band := cfg.PriorityBands[100]
				assert.Equal(t, uint64(1073741824), band.MaxBytes, "Band MaxBytes should be 1Gi")
				assert.Equal(t, uint64(5000), band.MaxRequests, "Band MaxRequests should be 5000")
			},
		},
		{
			name: "ShouldSucceed_WithOnlyMaxRequests_NoMaxBytes",
			apiConfig: &configapiv1.FlowControlConfig{
				MaxRequests: ptr.To(resource.MustParse("1000")),
				PriorityBands: []configapiv1.PriorityBandConfig{
					{
						Priority:    1,
						MaxRequests: ptr.To(resource.MustParse("500")),
					},
				},
			},
			assertion: func(t *testing.T, cfg *registry.Config) {
				assert.Equal(t, uint64(0), cfg.MaxBytes, "Global MaxBytes should be 0 (no global byte limit)")
				assert.Equal(t, uint64(1000), cfg.MaxRequests, "Global MaxRequests should be 1000")

				require.Contains(t, cfg.PriorityBands, 1)
				band := cfg.PriorityBands[1]
				assert.Equal(t, uint64(1_000_000_000) /* registry default: 1 GB */, band.MaxBytes,
					"Band MaxBytes should fall back to system default when not configured")
				assert.Equal(t, uint64(500), band.MaxRequests, "Band MaxRequests should be 500")
			},
		},
		{
			name: "ShouldSucceed_WithDefaultPriorityBandMaxRequests",
			apiConfig: &configapiv1.FlowControlConfig{
				DefaultPriorityBand: &configapiv1.PriorityBandConfig{
					MaxRequests: ptr.To(resource.MustParse("200")),
				},
			},
			assertion: func(t *testing.T, cfg *registry.Config) {
				require.NotNil(t, cfg.DefaultPriorityBand)
				assert.Equal(t, uint64(200), cfg.DefaultPriorityBand.MaxRequests,
					"DefaultPriorityBand MaxRequests should be translated")
			},
		},

		// --- MaxRequests: Defaulting Logic ---
		// Nil and explicit-zero band MaxRequests defaulting is covered by
		// ShouldApplyDefault_WhenBandMaxRequestsIsNilOrZero above.

		// --- MaxRequests: Validation Errors ---
		{
			name: "ShouldError_WithNegativeGlobalMaxRequests",
			apiConfig: &configapiv1.FlowControlConfig{
				MaxRequests: ptr.To(resource.MustParse("-1")),
			},
			expectedErr: "global MaxRequests must be non-negative",
		},
		{
			name: "ShouldError_WithNegativePriorityBandMaxRequests",
			apiConfig: &configapiv1.FlowControlConfig{
				PriorityBands: []configapiv1.PriorityBandConfig{
					{
						Priority:    1,
						MaxRequests: ptr.To(resource.MustParse("-100")),
					},
				},
			},
			expectedErr: "priority band 1 MaxRequests must be non-negative",
		},
		{
			name: "ShouldError_WithNegativeDefaultPriorityBandMaxRequests",
			apiConfig: &configapiv1.FlowControlConfig{
				DefaultPriorityBand: &configapiv1.PriorityBandConfig{
					MaxRequests: ptr.To(resource.MustParse("-5")),
				},
			},
			expectedErr: "default priority band MaxRequests must be non-negative",
		},

		// --- DefaultNegativePriorityBand ---
		{
			name: "ShouldSucceed_WithDefaultNegativePriorityBand",
			apiConfig: &configapiv1.FlowControlConfig{
				DefaultNegativePriorityBand: &configapiv1.PriorityBandConfig{
					MaxBytes: ptr.To(resource.MustParse("100")),
				},
			},
			assertion: func(t *testing.T, cfg *registry.Config) {
				require.NotNil(t, cfg.DefaultNegativePriorityBand)
				assert.Equal(t, uint64(100), cfg.DefaultNegativePriorityBand.MaxBytes,
					"DefaultNegativePriorityBand MaxBytes should be translated")
				assert.NotNil(t, cfg.DefaultNegativePriorityBand.OrderingPolicy,
					"DefaultNegativePriorityBand should have defaults applied")
			},
		},
		{
			name: "ShouldFallBackToDefaultBand_WhenNegativeBandIsNil",
			apiConfig: &configapiv1.FlowControlConfig{
				DefaultPriorityBand: &configapiv1.PriorityBandConfig{
					MaxBytes: ptr.To(resource.MustParse("500")),
				},
			},
			assertion: func(t *testing.T, cfg *registry.Config) {
				assert.Nil(t, cfg.DefaultNegativePriorityBand,
					"DefaultNegativePriorityBand should remain nil when not configured")
				require.NotNil(t, cfg.DefaultPriorityBand)
				assert.Equal(t, uint64(500), cfg.DefaultPriorityBand.MaxBytes)
			},
		},
		{
			name: "ShouldError_WithNegativeDefaultNegativePriorityBandMaxBytes",
			apiConfig: &configapiv1.FlowControlConfig{
				DefaultNegativePriorityBand: &configapiv1.PriorityBandConfig{
					MaxBytes: ptr.To(resource.MustParse("-1")),
				},
			},
			expectedErr: "default negative priority band MaxBytes must be non-negative",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			cfg, err := buildRegistryConfig(tc.apiConfig, defaults, handle, time.Minute)

			if tc.expectedErr != "" {
				require.Error(t, err, "buildRegistryConfig should return an error")
				assert.Contains(t, err.Error(), tc.expectedErr, "Error message should contain expected text")
				assert.Nil(t, cfg, "Config should be nil when error occurs")
			} else {
				require.NoError(t, err, "buildRegistryConfig should not return an error for valid input")
				require.NotNil(t, cfg, "Config should not be nil on success")
				if tc.assertion != nil {
					tc.assertion(t, cfg)
				}
			}
		})
	}
}

// --- Tests for buildFlowControlConfig ---
// Moved from flowcontrol/config_test.go TestNewConfigFromAPI.
// Table-driven to match the original style.

func TestBuildFlowControlConfig(t *testing.T) {
	t.Parallel()
	handle := newFlowControlTestHandle(t)

	const funcPolicyName = "func-policy"
	handle.AddPlugin(funcPolicyName, usagelimits.NewPolicyFunc(funcPolicyName,
		func(_ context.Context, _ float64, _ []int, ceilings []float64) {
			for i := range ceilings {
				ceilings[i] = 0.8
			}
		}))

	const structPolicyName = "struct-policy"
	handle.AddPlugin(structPolicyName, &constantPointEightPolicy{})

	testCases := []struct {
		name      string
		apiConfig *configapiv1.FlowControlConfig
		assertion func(*testing.T, *flowcontrol.Config)
	}{
		{
			name:      "Success - Nil Config defaults",
			apiConfig: nil,
			assertion: func(t *testing.T, cfg *flowcontrol.Config) {
				assert.NotNil(t, cfg.Registry, "Registry config sub-struct should be initialized even when API config is nil")
				assert.NotNil(t, cfg.Controller,
					"Controller config sub-struct should be initialized even when API config is nil")
				assert.NotZero(t, cfg.Controller.EnqueueChannelBufferSize,
					"Controller should contain default values (EnqueueChannelBufferSize) when API config is nil")
			},
		},
		{
			name: "Success - Explicit Values",
			apiConfig: &configapiv1.FlowControlConfig{
				MaxBytes: ptr.To(resource.MustParse("2048")),
			},
			assertion: func(t *testing.T, cfg *flowcontrol.Config) {
				assert.Equal(t, uint64(2048), cfg.Registry.MaxBytes,
					"MaxBytes should be correctly translated from resource.Quantity in API to uint64 in internal config")
			},
		},
		{
			name:      "Success - Default UsageLimitPolicy when UsageLimit is nil",
			apiConfig: nil,
			assertion: func(t *testing.T, cfg *flowcontrol.Config) {
				require.NotNil(t, cfg.UsageLimitPolicy, "UsageLimitPolicy should be resolved even when not explicitly configured")
				ceilings := computeLimits(t, cfg.UsageLimitPolicy, 0.5, []int{0})
				assert.Equal(t, []float64{1.0}, ceilings, "Default noop policy should return 1.0 (no gating)")
			},
		},
		{
			name: "Success - UsageLimitPolicyPluginRef is resolved",
			apiConfig: &configapiv1.FlowControlConfig{
				UsageLimitPolicyPluginRef: usagelimits.StaticUsageLimitPolicyType,
			},
			assertion: func(t *testing.T, cfg *flowcontrol.Config) {
				require.NotNil(t, cfg.UsageLimitPolicy, "UsageLimitPolicy should be resolved from the handle")
				ceilings := computeLimits(t, cfg.UsageLimitPolicy, 0.5, []int{0})
				assert.Equal(t, []float64{1.0}, ceilings, "Noop policy should return 1.0 (no gating)")
			},
		},
		{
			name: "Success - Func-based UsageLimitPolicy resolved via PluginRef",
			apiConfig: &configapiv1.FlowControlConfig{
				UsageLimitPolicyPluginRef: funcPolicyName,
			},
			assertion: func(t *testing.T, cfg *flowcontrol.Config) {
				require.NotNil(t, cfg.UsageLimitPolicy)
				for _, tc := range []struct {
					name       string
					priority   int
					saturation float64
				}{
					{"zero saturation", 0, 0.0},
					{"half saturation", 1, 0.5},
					{"full saturation", 5, 1.0},
				} {
					assert.Equal(t, []float64{0.8}, computeLimits(t, cfg.UsageLimitPolicy, tc.saturation, []int{tc.priority}),
						"func-based policy should return 0.8 at %s", tc.name)
				}
			},
		},
		{
			name: "Success - Struct-based UsageLimitPolicy resolved via PluginRef",
			apiConfig: &configapiv1.FlowControlConfig{
				UsageLimitPolicyPluginRef: structPolicyName,
			},
			assertion: func(t *testing.T, cfg *flowcontrol.Config) {
				require.NotNil(t, cfg.UsageLimitPolicy)
				for _, tc := range []struct {
					name       string
					priority   int
					saturation float64
				}{
					{"zero saturation", 0, 0.0},
					{"half saturation", 1, 0.5},
					{"full saturation", 5, 1.0},
				} {
					assert.Equal(t, []float64{0.8}, computeLimits(t, cfg.UsageLimitPolicy, tc.saturation, []int{tc.priority}),
						"struct-based policy should return 0.8 at %s", tc.name)
				}
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			cfg, err := buildFlowControlConfig(tc.apiConfig, handle)

			require.NoError(t, err, "buildFlowControlConfig should not return an error for valid configuration")
			require.NotNil(t, cfg, "buildFlowControlConfig should return a non-nil Config object on success")

			if tc.assertion != nil {
				tc.assertion(t, cfg)
			}
		})
	}
}

func TestBuildFlowControlConfig_Errors(t *testing.T) {
	t.Parallel()
	handle := newFlowControlTestHandle(t)

	t.Run("Error - UsageLimitPolicy plugin not found", func(t *testing.T) {
		t.Parallel()
		_, err := buildFlowControlConfig(&configapiv1.FlowControlConfig{
			UsageLimitPolicyPluginRef: "non-existent-policy",
		}, handle)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "non-existent-policy")
	})
}

func TestBuildFlowControlConfig_CrossReplica(t *testing.T) {
	t.Parallel()
	syncer := &testCrossReplicaSyncer{}
	handle := newFlowControlTestHandle(t)
	handle.AddPlugin("redis", syncer)
	handle.AddPlugin("not-a-syncer", usagelimits.NewConstPolicy("not-a-syncer", 1.0))

	t.Run("unset publishes nothing", func(t *testing.T) {
		t.Parallel()
		cfg, err := buildFlowControlConfig(&configapiv1.FlowControlConfig{}, handle)
		require.NoError(t, err)
		assert.Equal(t, controller.CrossReplicaConfig{}, cfg.CrossReplica)
	})

	t.Run("resolves every field", func(t *testing.T) {
		t.Parallel()
		cfg, err := buildFlowControlConfig(&configapiv1.FlowControlConfig{
			CrossReplica: &configapiv1.CrossReplicaConfig{
				SyncerPluginRef: "redis",
				SyncInterval:    &metav1.Duration{Duration: 50 * time.Millisecond},
				PublishTimeout:  &metav1.Duration{Duration: 2 * time.Second},
			},
		}, handle)
		require.NoError(t, err)
		assert.Equal(t, controller.CrossReplicaConfig{
			Syncer: syncer, SyncInterval: 50 * time.Millisecond, PublishTimeout: 2 * time.Second,
		}, cfg.CrossReplica)
	})

	t.Run("syncer ref is not a syncer", func(t *testing.T) {
		t.Parallel()
		_, err := buildFlowControlConfig(&configapiv1.FlowControlConfig{
			CrossReplica: &configapiv1.CrossReplicaConfig{SyncerPluginRef: "not-a-syncer"},
		}, handle)
		require.ErrorContains(t, err, "not-a-syncer")
	})

	t.Run("non-positive publish timeout", func(t *testing.T) {
		t.Parallel()
		_, err := buildFlowControlConfig(&configapiv1.FlowControlConfig{
			CrossReplica: &configapiv1.CrossReplicaConfig{PublishTimeout: &metav1.Duration{}},
		}, handle)
		require.ErrorContains(t, err, "flowControl.crossReplica.publishTimeout must be positive")
	})
}

func TestFlowControlSettingsConfiguredIncludesCrossReplica(t *testing.T) {
	t.Parallel()
	assert.True(t, flowControlSettingsConfigured(&configapiv1.FlowControlConfig{
		CrossReplica: &configapiv1.CrossReplicaConfig{SyncerPluginRef: "redis"},
	}))
}

func TestBuildPriorityBandPolicyDefaults(t *testing.T) {
	t.Parallel()

	t.Run("ShouldResolveDefaultOrderingAndFairnessPolicies", func(t *testing.T) {
		t.Parallel()
		handle := newFlowControlTestHandle(t)
		defaults, err := buildPriorityBandPolicyDefaults(handle)
		require.NoError(t, err)
		require.NotNil(t, defaults.OrderingPolicy)
		assert.Equal(t, fcfs.FCFSOrderingPolicyType, defaults.OrderingPolicy.TypedName().Name)
		require.NotNil(t, defaults.FairnessPolicy)
		assert.Equal(t, globalstrict.GlobalStrictFairnessPolicyType, defaults.FairnessPolicy.TypedName().Name)
	})
}

// constantPointEightPolicy is a hand-rolled UsageLimitPolicy implementation that always returns 0.8.
// It exists to show that any struct satisfying the interface can be registered and resolved,
// without relying on the usagelimits.NewPolicyFunc helper.
type constantPointEightPolicy struct{}

func (p *constantPointEightPolicy) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{
		Type: "constant-point-eight-policy-type",
		Name: "constant-point-eight-policy",
	}
}

func (p *constantPointEightPolicy) ComputeLimit(_ context.Context, _ float64, _ []int, ceilings []float64) {
	for i := range ceilings {
		ceilings[i] = 0.8
	}
}

var _ fwkfc.UsageLimitPolicy = (*constantPointEightPolicy)(nil)

// computeLimits invokes a UsageLimitPolicy with a framework-style output buffer (pre-filled with
// 1.0, sized to priorities) and returns the filled ceilings.
func computeLimits(t *testing.T, p fwkfc.UsageLimitPolicy, saturation float64, priorities []int) []float64 {
	t.Helper()
	ceilings := make([]float64, len(priorities))
	for i := range ceilings {
		ceilings[i] = 1.0
	}
	p.ComputeLimit(context.Background(), saturation, priorities, ceilings)
	return ceilings
}

func TestInvalidStandingRequestTTL(t *testing.T) {
	for _, tc := range []struct{ name, config string }{
		{"equal_to_band_budget", `{"priorityBands":[{"defaultRequestTTL":"3s","standingRequestTTL":"3s"}]}`},
		{"exceeds_inherited_budget", `{"defaultRequestTTL":"2s","defaultPriorityBand":{"standingRequestTTL":"3s"}}`},
		{"unbounded_band", `{"defaultNegativePriorityBand":{"defaultRequestTTL":"0s","standingRequestTTL":"3s"}}`},
		{"negative_budget", `{"priorityBands":[{"standingRequestTTL":"-1s"}]}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var cfg configapiv1.FlowControlConfig
			require.NoError(t, json.Unmarshal([]byte(tc.config), &cfg))
			_, err := buildFlowControlConfig(&cfg, newFlowControlTestHandle(t))
			require.ErrorContains(t, err, "standingRequestTTL")
		})
	}
}

func TestFlowQueueStandingBudget(t *testing.T) {
	var api configapiv1.FlowControlConfig
	require.NoError(t, json.Unmarshal([]byte(`{
		"defaultRequestTTL": "30s",
		"defaultPriorityBand": {"standingRequestTTL": "3s"},
		"defaultNegativePriorityBand": {"standingRequestTTL": "0s"},
		"priorityBands": [{"priority": 1}, {"priority": 2, "defaultRequestTTL": "5s", "standingRequestTTL": "1s"}]
	}`), &api))
	cfg, err := buildFlowControlConfig(&api, newFlowControlTestHandle(t))
	require.NoError(t, err)
	reg := registry.NewFlowRegistry(cfg.Registry, logr.Discard())
	reg.ApplyDesiredPriorities(map[int]struct{}{7: {}, -7: {}})
	for _, tc := range []struct {
		priority      int
		interval, ttl time.Duration
	}{
		{0, 30 * time.Second, 3 * time.Second},
		{1, 0, 0},
		{2, 5 * time.Second, time.Second},
		{7, 30 * time.Second, 3 * time.Second},
		{-7, 0, 0},
	} {
		key := fwkfc.FlowKey{Priority: tc.priority, ID: "client"}
		err := reg.WithConnection(key, func(conn contracts.ActiveFlowConnection) error {
			q, err := conn.GetDataPlane().ManagedQueue(key)
			require.NoError(t, err)
			if tc.ttl == 0 {
				require.Nil(t, q.StandingQueue())
				return nil
			}
			standing := q.StandingQueue()
			require.NotNil(t, standing)
			start := time.Unix(1, 0)
			standing.LongBudgetExpired(start, start.Add(tc.interval-time.Nanosecond))
			assert.True(t, standing.ExpiryCutoff(start.Add(tc.interval+tc.ttl), time.Time{}).IsZero(),
				"a wait shorter than the band's long budget does not make it standing")
			stands := start.Add(tc.interval)
			standing.LongBudgetExpired(start, stands)
			assert.True(t, standing.ExpiryCutoff(stands.Add(tc.ttl-time.Nanosecond), time.Time{}).IsZero())
			assert.True(t, standing.ExpiryCutoff(stands.Add(tc.ttl), time.Time{}).Equal(stands))
			return nil
		})
		require.NoError(t, err)
	}
}
