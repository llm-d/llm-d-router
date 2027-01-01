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

package controller

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
)

func TestNewConfig(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name        string
		opts        []ConfigOption
		expectErr   bool
		expectedCfg Config
	}{
		{
			name:      "Defaults_ShouldBeApplied_WhenNoOptionsProvided",
			opts:      nil,
			expectErr: false,
			expectedCfg: Config{
				DefaultRequestTTL:           defaultRequestTTL,
				NoEndpointRequestTTL:        defaultNoEndpointRequestTTL,
				ExpiryCleanupInterval:       defaultExpiryCleanupInterval,
				EnqueueChannelBufferSize:    defaultEnqueueChannelBufferSize,
				MaxRevocationsPerDecision:   defaultMaxRevocationsPerDecision,
				EvictionConfirmationGrace:   defaultEvictionConfirmationGrace,
				EvictionConfirmationTimeout: defaultEvictionConfirmationTimeout,
			},
		},
		{
			name: "ZeroDefaultRequestTTL_ShouldDisableTTL",
			opts: []ConfigOption{
				WithDefaultRequestTTL(0),
			},
			expectErr: false,
			expectedCfg: Config{
				DefaultRequestTTL:           0,
				NoEndpointRequestTTL:        defaultNoEndpointRequestTTL,
				ExpiryCleanupInterval:       defaultExpiryCleanupInterval,
				EnqueueChannelBufferSize:    defaultEnqueueChannelBufferSize,
				MaxRevocationsPerDecision:   defaultMaxRevocationsPerDecision,
				EvictionConfirmationGrace:   defaultEvictionConfirmationGrace,
				EvictionConfirmationTimeout: defaultEvictionConfirmationTimeout,
			},
		},
		{
			name: "WithDefaultRequestTTL_ShouldUpdateConfig",
			opts: []ConfigOption{
				WithDefaultRequestTTL(10 * time.Second),
			},
			expectErr: false,
			expectedCfg: Config{
				DefaultRequestTTL:           10 * time.Second,
				NoEndpointRequestTTL:        defaultNoEndpointRequestTTL,
				ExpiryCleanupInterval:       defaultExpiryCleanupInterval,
				EnqueueChannelBufferSize:    defaultEnqueueChannelBufferSize,
				MaxRevocationsPerDecision:   defaultMaxRevocationsPerDecision,
				EvictionConfirmationGrace:   defaultEvictionConfirmationGrace,
				EvictionConfirmationTimeout: defaultEvictionConfirmationTimeout,
			},
		},
		{
			name: "WithAllOptions_ShouldUpdateConfig",
			opts: []ConfigOption{
				WithDefaultRequestTTL(10 * time.Second),
				WithNoEndpointRequestTTL(5 * time.Minute),
				WithExpiryCleanupInterval(2 * time.Second),
				WithEnqueueChannelBufferSize(50),
			},
			expectErr: false,
			expectedCfg: Config{
				DefaultRequestTTL:           10 * time.Second,
				NoEndpointRequestTTL:        5 * time.Minute,
				ExpiryCleanupInterval:       2 * time.Second,
				EnqueueChannelBufferSize:    50,
				MaxRevocationsPerDecision:   defaultMaxRevocationsPerDecision,
				EvictionConfirmationGrace:   defaultEvictionConfirmationGrace,
				EvictionConfirmationTimeout: defaultEvictionConfirmationTimeout,
			},
		},
		{
			name: "ZeroNoEndpointRequestTTL_ShouldDisableEvictionWhilePoolIsEmpty",
			opts: []ConfigOption{
				WithNoEndpointRequestTTL(0),
			},
			expectErr: false,
			expectedCfg: Config{
				DefaultRequestTTL:           defaultRequestTTL,
				NoEndpointRequestTTL:        0,
				ExpiryCleanupInterval:       defaultExpiryCleanupInterval,
				EnqueueChannelBufferSize:    defaultEnqueueChannelBufferSize,
				MaxRevocationsPerDecision:   defaultMaxRevocationsPerDecision,
				EvictionConfirmationGrace:   defaultEvictionConfirmationGrace,
				EvictionConfirmationTimeout: defaultEvictionConfirmationTimeout,
			},
		},
		{
			name: "NegativeDefaultRequestTTL_ShouldError",
			opts: []ConfigOption{
				WithDefaultRequestTTL(-1 * time.Second),
			},
			expectErr: true,
		},
		{
			name: "NegativeNoEndpointRequestTTL_ShouldError",
			opts: []ConfigOption{
				WithNoEndpointRequestTTL(-1 * time.Second),
			},
			expectErr: true,
		},
		{
			name: "InvalidExpiryCleanupInterval_ShouldError",
			opts: []ConfigOption{
				WithExpiryCleanupInterval(-1 * time.Second),
			},
			expectErr: true,
		},
		{
			name: "ZeroExpiryCleanupInterval_ShouldError",
			opts: []ConfigOption{
				WithExpiryCleanupInterval(0),
			},
			expectErr: true,
		},
		{
			name: "InvalidEnqueueChannelBufferSize_ShouldError",
			opts: []ConfigOption{
				WithEnqueueChannelBufferSize(-1),
			},
			expectErr: true,
		},
		{
			name: "WithEvictionOptions_ShouldUpdateConfig",
			opts: []ConfigOption{
				WithEnableEviction(true),
				WithMaxRevocationsPerDecision(5),
				WithEvictionConfirmationGrace(50 * time.Millisecond),
				WithEvictionConfirmationTimeout(30 * time.Second),
			},
			expectErr: false,
			expectedCfg: Config{
				DefaultRequestTTL:           defaultRequestTTL,
				NoEndpointRequestTTL:        defaultNoEndpointRequestTTL,
				ExpiryCleanupInterval:       defaultExpiryCleanupInterval,
				EnqueueChannelBufferSize:    defaultEnqueueChannelBufferSize,
				EnableEviction:              true,
				MaxRevocationsPerDecision:   5,
				EvictionConfirmationGrace:   50 * time.Millisecond,
				EvictionConfirmationTimeout: 30 * time.Second,
			},
		},
		{
			name: "ZeroMaxRevocationsPerDecision_ShouldError",
			opts: []ConfigOption{
				WithMaxRevocationsPerDecision(0),
			},
			expectErr: true,
		},
		{
			name: "NegativeEvictionConfirmationGrace_ShouldError",
			opts: []ConfigOption{
				WithEvictionConfirmationGrace(-1 * time.Second),
			},
			expectErr: true,
		},
		{
			name: "ZeroEvictionConfirmationTimeout_ShouldError",
			opts: []ConfigOption{
				WithEvictionConfirmationTimeout(0),
			},
			expectErr: true,
		},
		{
			name: "WithStarvationProtectionThreshold_ShouldUpdateConfig",
			opts: []ConfigOption{
				WithStarvationProtectionThreshold(250 * time.Millisecond),
			},
			expectErr: false,
			expectedCfg: Config{
				DefaultRequestTTL:             defaultRequestTTL,
				NoEndpointRequestTTL:          defaultNoEndpointRequestTTL,
				ExpiryCleanupInterval:         defaultExpiryCleanupInterval,
				EnqueueChannelBufferSize:      defaultEnqueueChannelBufferSize,
				MaxRevocationsPerDecision:     defaultMaxRevocationsPerDecision,
				EvictionConfirmationGrace:     defaultEvictionConfirmationGrace,
				EvictionConfirmationTimeout:   defaultEvictionConfirmationTimeout,
				StarvationProtectionThreshold: 250 * time.Millisecond,
			},
		},
		{
			name: "ZeroStarvationProtectionThreshold_ShouldDisablePromotion",
			opts: []ConfigOption{
				WithStarvationProtectionThreshold(0),
			},
			expectErr: false,
			expectedCfg: Config{
				DefaultRequestTTL:             defaultRequestTTL,
				NoEndpointRequestTTL:          defaultNoEndpointRequestTTL,
				ExpiryCleanupInterval:         defaultExpiryCleanupInterval,
				EnqueueChannelBufferSize:      defaultEnqueueChannelBufferSize,
				MaxRevocationsPerDecision:     defaultMaxRevocationsPerDecision,
				EvictionConfirmationGrace:     defaultEvictionConfirmationGrace,
				EvictionConfirmationTimeout:   defaultEvictionConfirmationTimeout,
				StarvationProtectionThreshold: 0,
			},
		},
		{
			name: "NegativeStarvationProtectionThreshold_ShouldError",
			opts: []ConfigOption{
				WithStarvationProtectionThreshold(-1 * time.Millisecond),
			},
			expectErr: true,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			cfg, err := NewConfig(tc.opts...)

			if tc.expectErr {
				require.Error(t, err, "NewConfig should return an error for invalid input")
				assert.Nil(t, cfg, "Config should be nil when error occurs")
			} else {
				require.NoError(t, err, "NewConfig should not error for valid input")
				require.NotNil(t, cfg, "Config should not be nil on success")
				assert.Equal(t, tc.expectedCfg, *cfg, "Config should match expected structure")
			}
		})
	}
}

func TestNewConfigFromAPI(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name        string
		apiConfig   *configapiv1.FlowControlConfig
		assertion   func(*testing.T, *Config)
		expectedErr string
	}{
		{
			name:      "NilConfig_ShouldReturnSystemDefaults",
			apiConfig: nil,
			assertion: func(t *testing.T, cfg *Config) {
				assert.Equal(t, defaultExpiryCleanupInterval, cfg.ExpiryCleanupInterval,
					"ExpiryCleanupInterval should be defaulted")
				assert.Equal(t, defaultEnqueueChannelBufferSize, cfg.EnqueueChannelBufferSize,
					"EnqueueChannelBufferSize should be defaulted")
				assert.Equal(t, defaultRequestTTL, cfg.DefaultRequestTTL, "DefaultRequestTTL should be defaulted when unset")
				assert.Equal(t, defaultNoEndpointRequestTTL, cfg.NoEndpointRequestTTL,
					"NoEndpointRequestTTL should be defaulted when neither budget is configured")
			},
		},
		{
			name: "ValidConfig_ShouldTranslateFields",
			apiConfig: &configapiv1.FlowControlConfig{
				DefaultRequestTTL: &metav1.Duration{Duration: 5 * time.Minute},
			},
			assertion: func(t *testing.T, cfg *Config) {
				assert.Equal(t, 5*time.Minute, cfg.DefaultRequestTTL, "DefaultRequestTTL should be translated")
				// Defaults should still be applied for others
				assert.Equal(t, defaultExpiryCleanupInterval, cfg.ExpiryCleanupInterval)
			},
		},
		{
			name: "ValidConfig_ShouldTranslateAllExposedFields",
			apiConfig: &configapiv1.FlowControlConfig{
				DefaultRequestTTL: &metav1.Duration{Duration: 1 * time.Minute},
			},
			assertion: func(t *testing.T, cfg *Config) {
				assert.Equal(t, 1*time.Minute, cfg.DefaultRequestTTL)
			},
		},
		{
			// Splitting the regimes is opt-in: a configuration that names only DefaultRequestTTL states one bound on
			// queue wait, and it governs both regimes rather than picking up an unrequested cold-start budget.
			name: "DefaultRequestTTLAlone_ShouldGovernBothRegimes",
			apiConfig: &configapiv1.FlowControlConfig{
				DefaultRequestTTL: &metav1.Duration{Duration: 10 * time.Second},
			},
			assertion: func(t *testing.T, cfg *Config) {
				assert.Equal(t, 10*time.Second, cfg.DefaultRequestTTL, "DefaultRequestTTL should be translated")
				assert.Equal(t, 10*time.Second, cfg.NoEndpointRequestTTL,
					"an unset NoEndpointRequestTTL should follow DefaultRequestTTL")
			},
		},
		{
			name: "NoEndpointRequestTTL_ShouldOverrideInheritance",
			apiConfig: &configapiv1.FlowControlConfig{
				DefaultRequestTTL:    &metav1.Duration{Duration: 10 * time.Second},
				NoEndpointRequestTTL: &metav1.Duration{Duration: 5 * time.Minute},
			},
			assertion: func(t *testing.T, cfg *Config) {
				assert.Equal(t, 10*time.Second, cfg.DefaultRequestTTL, "DefaultRequestTTL should be translated")
				assert.Equal(t, 5*time.Minute, cfg.NoEndpointRequestTTL, "an explicit no-endpoint budget wins")
			},
		},
		{
			// "0s" is the documented way to disable eviction. Inheriting it keeps that meaning whole: a deployment that
			// disabled the TTL is not opted into shedding the moment its pool scales to zero.
			name: "ExplicitZeroRequestTTL_ShouldBeRespected",
			apiConfig: &configapiv1.FlowControlConfig{
				DefaultRequestTTL: &metav1.Duration{Duration: 0},
			},
			assertion: func(t *testing.T, cfg *Config) {
				assert.Equal(t, time.Duration(0), cfg.DefaultRequestTTL, "Explicit 0s TTL should be respected")
				assert.Equal(t, time.Duration(0), cfg.NoEndpointRequestTTL,
					"an explicit 0s must disable eviction in the empty-pool regime too")
			},
		},
		{
			name: "ExplicitZeroNoEndpointRequestTTL_ShouldNotInherit",
			apiConfig: &configapiv1.FlowControlConfig{
				DefaultRequestTTL:    &metav1.Duration{Duration: 10 * time.Second},
				NoEndpointRequestTTL: &metav1.Duration{Duration: 0},
			},
			assertion: func(t *testing.T, cfg *Config) {
				assert.Equal(t, time.Duration(0), cfg.NoEndpointRequestTTL,
					"an explicit 0s should disable eviction while the pool is empty, not inherit")
			},
		},
		{
			name: "InvalidConfig_NegativeRequestTTL_ShouldError",
			apiConfig: &configapiv1.FlowControlConfig{
				DefaultRequestTTL: &metav1.Duration{Duration: -1 * time.Minute},
			},
			expectedErr: "DefaultRequestTTL cannot be negative",
		},
		{
			name: "EnableEviction_ShouldTranslate_WithInternalDefaults",
			apiConfig: &configapiv1.FlowControlConfig{
				EnableEviction: true,
			},
			assertion: func(t *testing.T, cfg *Config) {
				assert.True(t, cfg.EnableEviction, "EnableEviction should be translated")
				// Pacing and sizing parameters are internal: defaulted here, derived at wiring time.
				assert.Equal(t, defaultMaxRevocationsPerDecision, cfg.MaxRevocationsPerDecision)
				assert.Equal(t, defaultEvictionConfirmationGrace, cfg.EvictionConfirmationGrace)
				assert.Equal(t, defaultEvictionConfirmationTimeout, cfg.EvictionConfirmationTimeout)
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			cfg, err := NewConfigFromAPI(tc.apiConfig)

			if tc.expectedErr != "" {
				require.Error(t, err, "NewConfigFromAPI should error for invalid config")
				assert.Contains(t, err.Error(), tc.expectedErr)
				assert.Nil(t, cfg)
			} else {
				require.NoError(t, err, "NewConfigFromAPI should not error")
				require.NotNil(t, cfg, "Config should not be nil")
				if tc.assertion != nil {
					tc.assertion(t, cfg)
				}
			}
		})
	}
}
