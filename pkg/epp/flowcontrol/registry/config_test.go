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

package registry

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/globalstrict"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/roundrobin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/weightedfairshare"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/ordering/edf"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/ordering/fcfs"
)

// newTestPriorityBandPolicyDefaults returns a PriorityBandPolicyDefaults populated with mock policies
// using the default policy refs (FCFS ordering, GlobalStrict fairness).
func newTestPriorityBandPolicyDefaults() PriorityBandPolicyDefaults {
	return PriorityBandPolicyDefaults{
		OrderingPolicy: &fwkfcmocks.MockOrderingPolicy{
			TypedNameV: plugin.TypedName{
				Type: fcfs.FCFSOrderingPolicyType,
				Name: fcfs.FCFSOrderingPolicyType,
			},
		},
		FairnessPolicy: &fwkfcmocks.MockFairnessPolicy{
			TypedNameV: plugin.TypedName{
				Type: globalstrict.GlobalStrictFairnessPolicyType,
				Name: globalstrict.GlobalStrictFairnessPolicyType,
			},
		},
	}
}

// mustBand is a helper to simplify test table setup.
// It panics if the band config creation fails, which should not happen with valid static inputs.
func mustBand(t *testing.T, priority int, opts ...PriorityBandConfigOption) *PriorityBandConfig {
	defaults := newTestPriorityBandPolicyDefaults()
	pb, err := NewPriorityBandConfig(priority, defaults, opts...)
	require.NoError(t, err, "failed to create test band")
	return pb
}

func TestNewConfig(t *testing.T) {
	t.Parallel()

	// Fair-admission policies carry the default names over other types, so validation must read the type.
	misnamedEDF := &fwkfcmocks.MockOrderingPolicy{TypedNameV: plugin.TypedName{
		Type: edf.EDFOrderingPolicyType, Name: DefaultOrderingPolicyRef,
	}}
	misnamedWeighted := &fwkfcmocks.MockFairnessPolicy{TypedNameV: plugin.TypedName{
		Type: weightedfairshare.WeightedFairShareFairnessPolicyType, Name: DefaultFairnessPolicyRef,
	}}

	testCases := []struct {
		name          string
		opts          []ConfigOption
		defaults      PriorityBandPolicyDefaults
		expectErr     bool
		expectedErrIs error // Optional: check for specific wrapped error
		assertion     func(*testing.T, *Config)
	}{
		// --- Success Paths ---
		{
			name: "ShouldApplySystemDefaults_WhenNoOptionsProvided",
			opts: []ConfigOption{
				WithPriorityBand(mustBand(t, 1)),
			},
			defaults: newTestPriorityBandPolicyDefaults(),
			assertion: func(t *testing.T, cfg *Config) {
				assert.Equal(t, defaultFlowGCTimeout, cfg.FlowGCTimeout, "FlowGCTimeout should be defaulted")
				assert.Equal(t, defaultPriorityBandGCTimeout, cfg.PriorityBandGCTimeout, "PriorityBandGCTimeout should be defaulted")

				// Verify Band Defaults
				require.Contains(t, cfg.PriorityBands, 1)
				band := cfg.PriorityBands[1]
				assert.Equal(t, DefaultOrderingPolicyRef, band.OrderingPolicy.TypedName().Name)
				require.NotNil(t, band.FairnessPolicy)
				assert.Equal(t, DefaultFairnessPolicyRef, band.FairnessPolicy.TypedName().Name)
				assert.Equal(t, defaultPriorityBandMaxBytes, band.MaxBytes)
				assert.Equal(t, defaultPriorityBandMaxRequests, band.MaxRequests)
			},
		},
		{
			name: "ShouldRespectGlobalOverrides",
			opts: []ConfigOption{
				WithMaxBytes(5000),
				WithFlowGCTimeout(1 * time.Hour),
				WithPriorityBandGCTimeout(2 * time.Hour),
				WithPriorityBand(mustBand(t, 1)),
			},
			defaults: newTestPriorityBandPolicyDefaults(),
			assertion: func(t *testing.T, cfg *Config) {
				assert.Equal(t, uint64(5000), cfg.MaxBytes)
				assert.Equal(t, 1*time.Hour, cfg.FlowGCTimeout)
				assert.Equal(t, 2*time.Hour, cfg.PriorityBandGCTimeout)
			},
		},
		{
			name: "ShouldApplyBandDefaults_WithRawStructLiterals",
			opts: []ConfigOption{
				WithPriorityBand(&PriorityBandConfig{Priority: 1}),
			},
			defaults: newTestPriorityBandPolicyDefaults(),
			assertion: func(t *testing.T, cfg *Config) {
				require.Contains(t, cfg.PriorityBands, 1)
				band := cfg.PriorityBands[1]
				assert.NotNil(t, band.FairnessPolicy)
				assert.Equal(t, DefaultFairnessPolicyRef, band.FairnessPolicy.TypedName().Name)
				assert.Equal(t, DefaultOrderingPolicyRef, band.OrderingPolicy.TypedName().Name)
			},
		},
		{
			name: "ShouldSucceed_WhenNoPriorityBandsDefined_WithDynamicDefaults",
			opts: []ConfigOption{
				// No WithPriorityBand options provided.
				// This relies entirely on dynamic provisioning.
			},
			defaults: newTestPriorityBandPolicyDefaults(),
			assertion: func(t *testing.T, cfg *Config) {
				assert.Len(t, cfg.PriorityBands, 1, "PriorityBands should contain only the always-injected priority 0")
				assert.Contains(t, cfg.PriorityBands, 0, "PriorityBands should contain priority 0")
				assert.Equal(t, defaultPriorityBandMaxBytes, cfg.PriorityBands[0].MaxBytes,
					"Auto-provisioned priority 0 band should receive the byte-size default")
				assert.Equal(t, defaultPriorityBandMaxRequests, cfg.PriorityBands[0].MaxRequests,
					"Auto-provisioned priority 0 band should receive the request-count default")
				require.NotNil(t, cfg.DefaultPriorityBand, "DefaultPriorityBand template must be initialized")
				assert.NotNil(t, cfg.DefaultPriorityBand.FairnessPolicy)
				assert.Equal(t, DefaultFairnessPolicyRef, cfg.DefaultPriorityBand.FairnessPolicy.TypedName().Name)
				assert.Equal(t, defaultPriorityBandMaxBytes, cfg.DefaultPriorityBand.MaxBytes,
					"Dynamic provisioning template should receive the byte-size default")
				assert.Equal(t, defaultPriorityBandMaxRequests, cfg.DefaultPriorityBand.MaxRequests,
					"Dynamic provisioning template should receive the request-count default")
			},
		},
		{
			name: "ShouldRespectCustomDefaultPriorityBand",
			opts: []ConfigOption{
				WithDefaultPriorityBand(&PriorityBandConfig{
					MaxBytes: 4242,
				}),
			},
			defaults: newTestPriorityBandPolicyDefaults(),
			assertion: func(t *testing.T, cfg *Config) {
				require.NotNil(t, cfg.DefaultPriorityBand)
				assert.Equal(t, uint64(4242), cfg.DefaultPriorityBand.MaxBytes)
				assert.NotNil(t, cfg.DefaultPriorityBand.FairnessPolicy)
				assert.Equal(t, DefaultFairnessPolicyRef, cfg.DefaultPriorityBand.FairnessPolicy.TypedName().Name)
				assert.Equal(t, DefaultOrderingPolicyRef, cfg.DefaultPriorityBand.OrderingPolicy.TypedName().Name)
			},
		},

		// --- Validation Errors (Global) ---
		{
			name:      "ShouldError_WhenFlowGCTimeoutIsInvalid",
			opts:      []ConfigOption{WithFlowGCTimeout(-1 * time.Second)},
			defaults:  newTestPriorityBandPolicyDefaults(),
			expectErr: true,
		},
		{
			name:      "ShouldError_WhenPriorityBandGCTimeoutIsNegative",
			opts:      []ConfigOption{WithPriorityBandGCTimeout(-1 * time.Second)},
			defaults:  newTestPriorityBandPolicyDefaults(),
			expectErr: true,
		},
		{
			name: "ShouldError_WhenPriorityBandGCTimeoutLessThanFlowGCTimeout",
			opts: []ConfigOption{
				WithFlowGCTimeout(10 * time.Minute),
				WithPriorityBandGCTimeout(5 * time.Minute), // Less than flow timeout
			},
			defaults:  newTestPriorityBandPolicyDefaults(),
			expectErr: true,
		},
		{
			name: "ShouldSucceed_WhenPriorityBandGCTimeoutEqualToFlowGCTimeout",
			opts: []ConfigOption{
				WithFlowGCTimeout(10 * time.Minute),
				WithPriorityBandGCTimeout(10 * time.Minute), // Equal is OK
			},
			defaults: newTestPriorityBandPolicyDefaults(),
			assertion: func(t *testing.T, cfg *Config) {
				assert.Equal(t, 10*time.Minute, cfg.PriorityBandGCTimeout)
			},
		},
		{
			name: "ShouldSucceed_WhenPriorityBandGCTimeoutGreaterThanFlowGCTimeout",
			opts: []ConfigOption{
				WithFlowGCTimeout(5 * time.Minute),
				WithPriorityBandGCTimeout(15 * time.Minute),
			},
			defaults: newTestPriorityBandPolicyDefaults(),
			assertion: func(t *testing.T, cfg *Config) {
				assert.Equal(t, 15*time.Minute, cfg.PriorityBandGCTimeout)
			},
		},

		// --- Validation Errors (Bands) ---
		{
			name: "ShouldError_WhenDuplicatePriorityLevelAdded",
			opts: []ConfigOption{
				WithPriorityBand(mustBand(t, 1)),
				WithPriorityBand(mustBand(t, 1)), // Same priority level
			},
			defaults:  newTestPriorityBandPolicyDefaults(),
			expectErr: true,
		},
		{
			name:      "ShouldError_WhenBandIsNil",
			opts:      []ConfigOption{WithPriorityBand(nil)},
			defaults:  newTestPriorityBandPolicyDefaults(),
			expectErr: true,
		},

		// --- Validation Errors (Fair Admission) ---
		{
			name: "ShouldError_WhenFairAdmissionBandUsesNonFCFSOrdering",
			opts: []ConfigOption{
				WithPriorityBand(&PriorityBandConfig{Priority: 1, FairAdmission: true, OrderingPolicy: misnamedEDF}),
			},
			defaults:      newTestPriorityBandPolicyDefaults(),
			expectErr:     true,
			expectedErrIs: errFairAdmissionPolicy,
		},
		{
			name:          "ShouldError_WhenFairAdmissionTemplateUsesWeightedFairShare",
			opts:          []ConfigOption{WithDefaultPriorityBand(&PriorityBandConfig{FairAdmission: true, FairnessPolicy: misnamedWeighted})},
			defaults:      newTestPriorityBandPolicyDefaults(),
			expectErr:     true,
			expectedErrIs: errFairAdmissionPolicy,
		},
		{
			name: "ShouldSucceed_WhenBandWithoutFairAdmissionUsesEDFAndWeightedFairShare",
			opts: []ConfigOption{
				WithPriorityBand(&PriorityBandConfig{Priority: 1, OrderingPolicy: misnamedEDF, FairnessPolicy: misnamedWeighted}),
			},
			defaults: newTestPriorityBandPolicyDefaults(),
			assertion: func(t *testing.T, cfg *Config) {
				assert.Equal(t, edf.EDFOrderingPolicyType, cfg.PriorityBands[1].OrderingPolicy.TypedName().Type)
			},
		},

		// --- Hydration Failures ---
		{
			name:      "ShouldError_WhenDefaultPolicyMissingFromDefaults",
			opts:      []ConfigOption{WithPriorityBand(&PriorityBandConfig{Priority: 1})},
			defaults:  PriorityBandPolicyDefaults{}, // Zero value: nil policies trigger the error path.
			expectErr: true,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			cfg, err := NewConfig(tc.defaults, tc.opts...)

			if tc.expectErr {
				require.Error(t, err, "expected validation error")
				if tc.expectedErrIs != nil {
					assert.ErrorIs(t, err, tc.expectedErrIs)
				}
				assert.Nil(t, cfg, "config should be nil on error")
			} else {
				require.NoError(t, err, "unexpected configuration error")
				require.NotNil(t, cfg, "config should not be nil on success")
				if tc.assertion != nil {
					tc.assertion(t, cfg)
				}
			}
		})
	}
}

func TestNewPriorityBandConfig(t *testing.T) {
	t.Parallel()
	defaults := newTestPriorityBandPolicyDefaults()

	mockEDFOrdering := &fwkfcmocks.MockOrderingPolicy{
		TypedNameV: plugin.TypedName{
			Type: edf.EDFOrderingPolicyType,
			Name: edf.EDFOrderingPolicyType,
		},
	}
	mockRRFairness := &fwkfcmocks.MockFairnessPolicy{
		TypedNameV: plugin.TypedName{
			Type: roundrobin.RoundRobinFairnessPolicyType,
			Name: roundrobin.RoundRobinFairnessPolicyType,
		},
	}

	t.Run("ShouldApplyUserOverrides", func(t *testing.T) {
		t.Parallel()
		pb, err := NewPriorityBandConfig(1, defaults, WithBandMaxBytes(999), WithOrderingPolicy(mockEDFOrdering), WithFairnessPolicy(mockRRFairness))
		require.NoError(t, err)
		assert.Equal(t, uint64(999), pb.MaxBytes)
		require.NotNil(t, pb.OrderingPolicy)
		assert.Equal(t, edf.EDFOrderingPolicyType, pb.OrderingPolicy.TypedName().Name)
		require.NotNil(t, pb.FairnessPolicy)
		assert.Equal(t, roundrobin.RoundRobinFairnessPolicyType, pb.FairnessPolicy.TypedName().Name)
	})

	t.Run("ShouldError_WhenNilPolicyProvided", func(t *testing.T) {
		t.Parallel()
		pb, err := NewPriorityBandConfig(1, defaults, WithFairnessPolicy(nil))
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "fairness policy cannot be nil")
		assert.Nil(t, pb)
	})

	t.Run("ShouldPreserveOmittedRequestTTL", func(t *testing.T) {
		t.Parallel()
		pb, err := NewPriorityBandConfig(1, defaults)
		require.NoError(t, err)
		assert.Nil(t, pb.DefaultRequestTTL)
	})

	t.Run("ShouldPreserveExplicitZeroRequestTTL", func(t *testing.T) {
		t.Parallel()
		pb, err := NewPriorityBandConfig(1, defaults, WithBandDefaultRequestTTL(0))
		require.NoError(t, err)
		require.NotNil(t, pb.DefaultRequestTTL)
		assert.Zero(t, *pb.DefaultRequestTTL)
	})

	t.Run("ShouldRejectNegativeRequestTTL", func(t *testing.T) {
		t.Parallel()
		pb, err := NewPriorityBandConfig(1, defaults, WithBandDefaultRequestTTL(-time.Second))
		require.Error(t, err)
		assert.Nil(t, pb)
		assert.Contains(t, err.Error(), "defaultRequestTTL cannot be negative")
	})
}

func TestConfig_Partition(t *testing.T) {
	t.Parallel()
	defaults := newTestPriorityBandPolicyDefaults()

	// Setup:
	// Global: 103 MaxBytes.
	// Band 1: 55 MaxBytes.
	// Band 2: 0 MaxBytes (will default to 1GB).
	// Band 3: 20 MaxBytes.
	cfg, err := NewConfig(
		defaults,
		WithMaxBytes(103),
		WithPriorityBand(mustBand(t, 1, WithBandMaxBytes(55))),
		WithPriorityBand(mustBand(t, 2, WithBandMaxBytes(0))), // Explicit 0 implies default behavior via logic.
		WithPriorityBand(mustBand(t, 3, WithBandMaxBytes(20))),
	)
	require.NoError(t, err)

	// NewConfig applies defaults. If we passed 0 to NewPriorityBandConfig, it became 1GB.
	// We need to check what the setup resulted in.
	expectedBand2Total := defaultPriorityBandMaxBytes
	assert.Equal(t, expectedBand2Total, cfg.PriorityBands[2].MaxBytes, "Band 2 should have been defaulted")
}

func TestConfig_Clone(t *testing.T) {
	t.Parallel()
	defaults := newTestPriorityBandPolicyDefaults()

	original, err := NewConfig(
		defaults,
		WithMaxBytes(1000),
		WithPriorityBand(mustBand(t, 1)),
		WithPriorityBand(mustBand(t, 2)),
	)
	require.NoError(t, err, "Setup failed")

	t.Run("ShouldReturnNil_ForNilReceiver", func(t *testing.T) {
		var nilConfig *Config
		assert.Nil(t, nilConfig.Clone())
	})

	t.Run("ShouldCreateDeepCopy", func(t *testing.T) {
		clone := original.Clone()

		require.NotSame(t, original, clone, "Struct pointers should differ")
		require.NotSame(t, original.PriorityBands[1], clone.PriorityBands[1],
			"Map values (pointers to bands) should differ")
		assert.Equal(t, original.MaxBytes, clone.MaxBytes)
	})

	t.Run("ShouldIsolateModifications", func(t *testing.T) {
		clone := original.Clone()

		// Modify the clone's map entry.
		clone.PriorityBands[1].MaxBytes = 99999

		assert.Equal(t, defaultPriorityBandMaxBytes, original.PriorityBands[1].MaxBytes)
		assert.Equal(t, uint64(99999), clone.PriorityBands[1].MaxBytes)
	})

	t.Run("ShouldDeepCopyDefaultPriorityBand", func(t *testing.T) {
		t.Parallel()
		defaults := newTestPriorityBandPolicyDefaults()
		defaultBand, err := NewPriorityBandConfig(0, defaults, WithBandDefaultRequestTTL(time.Minute))
		require.NoError(t, err)
		original, err := NewConfig(defaults, WithDefaultPriorityBand(defaultBand))
		require.NoError(t, err)

		clone := original.Clone()

		require.NotSame(t, original.DefaultPriorityBand, clone.DefaultPriorityBand,
			"Clone should have a distinct pointer for DefaultPriorityBand")
		require.NotSame(t, original.DefaultPriorityBand.DefaultRequestTTL, clone.DefaultPriorityBand.DefaultRequestTTL,
			"Clone should have a distinct pointer for DefaultRequestTTL")
	})
}

func TestNewConfig_DefaultNegativePriorityBand(t *testing.T) {
	t.Parallel()
	defaults := newTestPriorityBandPolicyDefaults()

	t.Run("ShouldAcceptNegativeBandTemplate", func(t *testing.T) {
		t.Parallel()
		cfg, err := NewConfig(defaults,
			WithDefaultNegativePriorityBand(&PriorityBandConfig{
				MaxBytes: 500,
			}),
		)
		require.NoError(t, err)
		require.NotNil(t, cfg.DefaultNegativePriorityBand)
		assert.Equal(t, uint64(500), cfg.DefaultNegativePriorityBand.MaxBytes)
		assert.NotNil(t, cfg.DefaultNegativePriorityBand.OrderingPolicy,
			"Defaults should be applied to DefaultNegativePriorityBand")
	})

	t.Run("ShouldApplyCapacityDefaults_ToEmptyNegativeBandTemplate", func(t *testing.T) {
		t.Parallel()
		cfg, err := NewConfig(defaults,
			WithDefaultNegativePriorityBand(&PriorityBandConfig{}),
		)
		require.NoError(t, err)
		require.NotNil(t, cfg.DefaultNegativePriorityBand)
		// Zero capacity values are treated as unset: bands are always bounded, never zero-capacity.
		assert.Equal(t, defaultPriorityBandMaxBytes, cfg.DefaultNegativePriorityBand.MaxBytes)
		assert.Equal(t, defaultPriorityBandMaxRequests, cfg.DefaultNegativePriorityBand.MaxRequests)
	})

	t.Run("ShouldCloneNegativeBandTemplate", func(t *testing.T) {
		t.Parallel()
		original, err := NewConfig(defaults,
			WithDefaultNegativePriorityBand(&PriorityBandConfig{
				MaxBytes: 200,
			}),
		)
		require.NoError(t, err)

		clone := original.Clone()
		require.NotNil(t, clone.DefaultNegativePriorityBand)
		require.NotSame(t, original.DefaultNegativePriorityBand, clone.DefaultNegativePriorityBand,
			"Clone should have a distinct pointer for DefaultNegativePriorityBand")
		assert.Equal(t, original.DefaultNegativePriorityBand.MaxBytes, clone.DefaultNegativePriorityBand.MaxBytes)
	})
}
