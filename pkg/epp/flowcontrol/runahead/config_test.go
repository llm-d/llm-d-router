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

package runahead

import (
	"encoding/json"
	"math"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/yaml"
)

func TestDefaultConfigValidAndMatchesRFC(t *testing.T) {
	t.Parallel()
	cfg := DefaultConfig()
	require.NoError(t, cfg.Validate())

	assert.Equal(t, time.Second, cfg.ControlInterval)
	assert.Equal(t, int64(0), cfg.MinLimit)
	require.NotNil(t, cfg.MaxLimit)
	assert.Equal(t, int64(16), *cfg.MaxLimit)
	assert.Equal(t, int64(0), cfg.StaticFallback)
	assert.Equal(t, 1.5, cfg.PrefillMargin)
	assert.Equal(t, 30*time.Second, cfg.KVLeaseTTL)
	assert.Equal(t, 0.25, cfg.SafetyFactor)
	assert.Equal(t, 10*time.Second, cfg.WarmupWindow)
	assert.Equal(t, 5, cfg.MinSamples)
	assert.Equal(t, 30*time.Second, cfg.RateWindow)
	assert.Equal(t, 0.10, cfg.PrefillEWMAAlpha)
	assert.Equal(t, 5*time.Second, cfg.StallGrace)
	assert.Equal(t, 2*time.Second, cfg.MaxTelemetryAge)
}

func TestConfigApplyDefaultsPreservesExplicitValues(t *testing.T) {
	t.Parallel()
	var nilCfg *Config
	nilCfg.ApplyDefaults()

	var empty Config
	empty.ApplyDefaults()
	assert.Equal(t, DefaultConfig(), empty)
	require.NoError(t, empty.Validate())

	custom := Config{
		ControlInterval:  500 * time.Millisecond,
		MinLimit:         2,
		MaxLimit:         ptr.To(int64(8)),
		StaticFallback:   4,
		PrefillMargin:    2.0,
		KVLeaseTTL:       45 * time.Second,
		SafetyFactor:     0.8,
		WarmupWindow:     15 * time.Second,
		MinSamples:       10,
		RateWindow:       45 * time.Second,
		PrefillEWMAAlpha: 0.25,
		StallGrace:       6 * time.Second,
		MaxTelemetryAge:  3 * time.Second,
	}
	want := custom
	custom.ApplyDefaults()
	assert.Equal(t, want, custom)

	invalid := Config{PrefillMargin: math.NaN(), SafetyFactor: -1, ControlInterval: -time.Second}
	invalid.ApplyDefaults()
	assert.True(t, math.IsNaN(invalid.PrefillMargin))
	assert.Equal(t, -1.0, invalid.SafetyFactor)
	assert.Equal(t, -time.Second, invalid.ControlInterval)
	require.Error(t, invalid.Validate())
}

func TestConfigExplicitZeroMaxLimitRoundTrip(t *testing.T) {
	t.Parallel()
	cfg := DefaultConfig()
	cfg.MaxLimit = ptr.To(int64(0))
	cfg.RateWindow = 45 * time.Second
	cfg.ApplyDefaults()
	require.NotNil(t, cfg.MaxLimit)
	assert.Equal(t, int64(0), *cfg.MaxLimit)
	assert.Equal(t, 45*time.Second, cfg.RateWindow)
	require.NoError(t, cfg.Validate())

	rawJSON, err := json.Marshal(cfg)
	require.NoError(t, err)
	var fromJSON Config
	require.NoError(t, json.Unmarshal(rawJSON, &fromJSON))
	fromJSON.ApplyDefaults()
	require.NotNil(t, fromJSON.MaxLimit)
	assert.Equal(t, int64(0), *fromJSON.MaxLimit)
	assert.Equal(t, 45*time.Second, fromJSON.RateWindow)
	require.NoError(t, fromJSON.Validate())

	rawYAML, err := yaml.Marshal(cfg)
	require.NoError(t, err)
	var fromYAML Config
	require.NoError(t, yaml.Unmarshal(rawYAML, &fromYAML))
	fromYAML.ApplyDefaults()
	require.NotNil(t, fromYAML.MaxLimit)
	assert.Equal(t, int64(0), *fromYAML.MaxLimit)
	assert.Equal(t, 45*time.Second, fromYAML.RateWindow)
	require.NoError(t, fromYAML.Validate())
}

func TestConfigValidateBoundaryValid(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name   string
		mutate func(*Config)
	}{
		{
			name: "min_control_interval",
			mutate: func(c *Config) {
				c.ControlInterval = MinControlInterval
				c.WarmupWindow = MinControlInterval
				c.StallGrace = MinControlInterval
			},
		},
		{
			name: "equal_limits_at_max_int32",
			mutate: func(c *Config) {
				c.MinLimit = math.MaxInt32
				c.StaticFallback = math.MaxInt32
				c.MaxLimit = ptr.To(int64(math.MaxInt32))
			},
		},
		{
			name: "zero_limits",
			mutate: func(c *Config) {
				c.MinLimit = 0
				c.StaticFallback = 0
				c.MaxLimit = ptr.To(int64(0))
			},
		},
		{
			name: "margin_and_factors_at_bounds",
			mutate: func(c *Config) {
				c.PrefillMargin = 1.0
				c.SafetyFactor = 1.0
				c.RateWindow = c.ControlInterval
				c.PrefillEWMAAlpha = 1.0
				c.MinSamples = 1
			},
		},
		{
			name: "rate_window_at_max",
			mutate: func(c *Config) {
				c.RateWindow = MaxRateWindow
			},
		},
		{
			name: "stall_grace_equals_lease_ttl",
			mutate: func(c *Config) {
				c.StallGrace = c.KVLeaseTTL
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			cfg := DefaultConfig()
			tt.mutate(&cfg)
			require.NoError(t, cfg.Validate())
		})
	}
}

func TestConfigValidateInvalid(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name   string
		mutate func(*Config)
	}{
		{name: "control_interval_negative", mutate: func(c *Config) { c.ControlInterval = -time.Second }},
		{name: "control_interval_too_short", mutate: func(c *Config) { c.ControlInterval = 249 * time.Millisecond }},
		{name: "min_limit_negative", mutate: func(c *Config) { c.MinLimit = -1 }},
		{name: "static_below_min", mutate: func(c *Config) { c.MinLimit = 4; c.StaticFallback = 3 }},
		{name: "max_limit_nil", mutate: func(c *Config) { c.MaxLimit = nil }},
		{name: "max_below_static", mutate: func(c *Config) { c.StaticFallback = 5; c.MaxLimit = ptr.To(int64(4)) }},
		{name: "max_above_int32", mutate: func(c *Config) { c.MaxLimit = ptr.To(int64(math.MaxInt32) + 1) }},
		{name: "prefill_margin_below_one", mutate: func(c *Config) { c.PrefillMargin = 0.99 }},
		{name: "prefill_margin_nan", mutate: func(c *Config) { c.PrefillMargin = math.NaN() }},
		{name: "prefill_margin_inf", mutate: func(c *Config) { c.PrefillMargin = math.Inf(1) }},
		{name: "kv_lease_ttl_zero", mutate: func(c *Config) { c.KVLeaseTTL = 0 }},
		{name: "kv_lease_ttl_negative", mutate: func(c *Config) { c.KVLeaseTTL = -time.Second }},
		{name: "safety_factor_zero", mutate: func(c *Config) { c.SafetyFactor = 0 }},
		{name: "safety_factor_above_one", mutate: func(c *Config) { c.SafetyFactor = 1.01 }},
		{name: "safety_factor_nan", mutate: func(c *Config) { c.SafetyFactor = math.NaN() }},
		{name: "safety_factor_inf", mutate: func(c *Config) { c.SafetyFactor = math.Inf(1) }},
		{name: "warmup_negative", mutate: func(c *Config) { c.WarmupWindow = -time.Second }},
		{name: "warmup_below_interval", mutate: func(c *Config) { c.WarmupWindow = 500 * time.Millisecond }},
		{name: "min_samples_zero", mutate: func(c *Config) { c.MinSamples = 0 }},
		{name: "rate_window_negative", mutate: func(c *Config) { c.RateWindow = -time.Second }},
		{name: "rate_window_zero", mutate: func(c *Config) { c.RateWindow = 0 }},
		{name: "rate_window_below_interval", mutate: func(c *Config) { c.RateWindow = 500 * time.Millisecond }},
		{name: "rate_window_above_max", mutate: func(c *Config) { c.RateWindow = MaxRateWindow + time.Second }},
		{name: "prefill_alpha_zero", mutate: func(c *Config) { c.PrefillEWMAAlpha = 0 }},
		{name: "prefill_alpha_above_one", mutate: func(c *Config) { c.PrefillEWMAAlpha = 1.1 }},
		{name: "prefill_alpha_nan", mutate: func(c *Config) { c.PrefillEWMAAlpha = math.NaN() }},
		{name: "prefill_alpha_inf", mutate: func(c *Config) { c.PrefillEWMAAlpha = math.Inf(1) }},
		{name: "stall_grace_negative", mutate: func(c *Config) { c.StallGrace = -time.Second }},
		{name: "stall_grace_below_interval", mutate: func(c *Config) { c.StallGrace = 500 * time.Millisecond }},
		{name: "stall_grace_above_lease_ttl", mutate: func(c *Config) { c.StallGrace = 31 * time.Second }},
		{name: "max_telemetry_age_zero", mutate: func(c *Config) { c.MaxTelemetryAge = 0 }},
		{name: "max_telemetry_age_negative", mutate: func(c *Config) { c.MaxTelemetryAge = -time.Second }},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			cfg := DefaultConfig()
			tt.mutate(&cfg)
			require.Error(t, cfg.Validate())
		})
	}
}
