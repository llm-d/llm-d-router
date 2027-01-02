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

func TestConfigDefaults(t *testing.T) {
	t.Parallel()
	wantDefault := Config{
		ControlInterval: time.Second, MaxLimit: ptr.To(int64(16)), PrefillMargin: 1.5, KVLeaseTTL: 30 * time.Second,
		SafetyFactor: 0.25, WarmupWindow: 10 * time.Second, MinSamples: 5, RateWindow: 30 * time.Second,
		PrefillEWMAAlpha: 0.10, StallGrace: 5 * time.Second, MaxTelemetryAge: 2 * time.Second,
	}
	assert.Equal(t, wantDefault, DefaultConfig())
	require.NoError(t, DefaultConfig().Validate())

	var nilCfg *Config
	nilCfg.ApplyDefaults()
	var empty Config
	empty.ApplyDefaults()
	assert.Equal(t, wantDefault, empty)

	wantCustom := Config{
		ControlInterval: 500 * time.Millisecond, MinLimit: 2, MaxLimit: ptr.To(int64(8)), StaticFallback: 4,
		PrefillMargin: 2.0, KVLeaseTTL: 45 * time.Second, SafetyFactor: 0.8, WarmupWindow: 15 * time.Second,
		MinSamples: 10, RateWindow: 45 * time.Second, PrefillEWMAAlpha: 0.25, StallGrace: 6 * time.Second, MaxTelemetryAge: 3 * time.Second,
	}
	custom := wantCustom
	custom.MaxLimit = ptr.To(*wantCustom.MaxLimit)
	custom.ApplyDefaults()
	require.NotNil(t, custom.MaxLimit)
	assert.Equal(t, int64(8), *custom.MaxLimit)
	assert.Equal(t, wantCustom, custom)
}

func TestConfigApplyDefaultsPreservesInvalid(t *testing.T) {
	t.Parallel()
	invalid := Config{PrefillMargin: math.NaN(), SafetyFactor: -1, ControlInterval: -time.Second}
	invalid.ApplyDefaults()
	assert.True(t, math.IsNaN(invalid.PrefillMargin) && invalid.SafetyFactor == -1 && invalid.ControlInterval == -time.Second)
	require.Error(t, invalid.Validate())
}

func TestConfigZeroMaxLimitRoundTrip(t *testing.T) {
	t.Parallel()
	zeroMax := DefaultConfig()
	zeroMax.MaxLimit, zeroMax.RateWindow = ptr.To(int64(0)), 45*time.Second
	zeroMax.ApplyDefaults()
	require.True(t, zeroMax.MaxLimit != nil && *zeroMax.MaxLimit == 0)
	require.NoError(t, zeroMax.Validate())
	for _, c := range []struct {
		m func(any) ([]byte, error)
		u func([]byte, any) error
	}{{json.Marshal, json.Unmarshal}, {yaml.Marshal, func(b []byte, v any) error { return yaml.Unmarshal(b, v) }}} {
		raw, err := c.m(zeroMax)
		require.NoError(t, err)
		var decoded Config
		require.NoError(t, c.u(raw, &decoded))
		decoded.ApplyDefaults()
		require.True(t, decoded.MaxLimit != nil && *decoded.MaxLimit == 0 && decoded.RateWindow == 45*time.Second && decoded.Validate() == nil)
	}
}

func TestConfigValidateBoundaryValid(t *testing.T) {
	t.Parallel()
	for _, tt := range []struct {
		name   string
		mutate func(*Config)
	}{
		{"min_control_interval", func(c *Config) {
			c.ControlInterval, c.WarmupWindow, c.StallGrace = MinControlInterval, MinControlInterval, MinControlInterval
		}},
		{"equal_limits_at_max_int32", func(c *Config) {
			c.MinLimit, c.StaticFallback, c.MaxLimit = math.MaxInt32, math.MaxInt32, ptr.To(int64(math.MaxInt32))
		}},
		{"zero_limits", func(c *Config) { c.MinLimit, c.StaticFallback, c.MaxLimit = 0, 0, ptr.To(int64(0)) }},
		{"margin_and_factors_at_bounds", func(c *Config) {
			c.PrefillMargin, c.SafetyFactor, c.RateWindow, c.PrefillEWMAAlpha, c.MinSamples = 1, 1, c.ControlInterval, 1, 1
		}},
		{"rate_window_at_max", func(c *Config) { c.RateWindow = MaxRateWindow }},
		{"stall_grace_equals_lease_ttl", func(c *Config) { c.StallGrace = c.KVLeaseTTL }},
	} {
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
	for _, tt := range []struct {
		name   string
		mutate func(*Config)
	}{
		{"control_interval_negative", func(c *Config) { c.ControlInterval = -time.Second }},
		{"control_interval_too_short", func(c *Config) { c.ControlInterval = 249 * time.Millisecond }},
		{"min_limit_negative", func(c *Config) { c.MinLimit = -1 }},
		{"static_below_min", func(c *Config) { c.MinLimit, c.StaticFallback = 4, 3 }},
		{"max_limit_nil", func(c *Config) { c.MaxLimit = nil }},
		{"max_below_static", func(c *Config) { c.StaticFallback, c.MaxLimit = 5, ptr.To(int64(4)) }},
		{"max_above_int32", func(c *Config) { c.MaxLimit = ptr.To(int64(math.MaxInt32) + 1) }},
		{"prefill_margin_below_one", func(c *Config) { c.PrefillMargin = 0.99 }},
		{"prefill_margin_nan", func(c *Config) { c.PrefillMargin = math.NaN() }},
		{"prefill_margin_inf", func(c *Config) { c.PrefillMargin = math.Inf(1) }},
		{"prefill_margin_neg_inf", func(c *Config) { c.PrefillMargin = math.Inf(-1) }},
		{"kv_lease_ttl_zero", func(c *Config) { c.KVLeaseTTL = 0 }},
		{"kv_lease_ttl_negative", func(c *Config) { c.KVLeaseTTL = -time.Second }},
		{"safety_factor_zero", func(c *Config) { c.SafetyFactor = 0 }},
		{"safety_factor_above_one", func(c *Config) { c.SafetyFactor = 1.01 }},
		{"safety_factor_nan", func(c *Config) { c.SafetyFactor = math.NaN() }},
		{"safety_factor_inf", func(c *Config) { c.SafetyFactor = math.Inf(1) }},
		{"warmup_negative", func(c *Config) { c.WarmupWindow = -time.Second }},
		{"warmup_below_interval", func(c *Config) { c.WarmupWindow = 500 * time.Millisecond }},
		{"min_samples_zero", func(c *Config) { c.MinSamples = 0 }},
		{"rate_window_negative", func(c *Config) { c.RateWindow = -time.Second }},
		{"rate_window_zero", func(c *Config) { c.RateWindow = 0 }},
		{"rate_window_below_interval", func(c *Config) { c.RateWindow = 500 * time.Millisecond }},
		{"rate_window_above_max", func(c *Config) { c.RateWindow = MaxRateWindow + time.Second }},
		{"prefill_alpha_zero", func(c *Config) { c.PrefillEWMAAlpha = 0 }},
		{"prefill_alpha_above_one", func(c *Config) { c.PrefillEWMAAlpha = 1.1 }},
		{"prefill_alpha_nan", func(c *Config) { c.PrefillEWMAAlpha = math.NaN() }},
		{"prefill_alpha_inf", func(c *Config) { c.PrefillEWMAAlpha = math.Inf(1) }},
		{"stall_grace_negative", func(c *Config) { c.StallGrace = -time.Second }},
		{"stall_grace_below_interval", func(c *Config) { c.StallGrace = 500 * time.Millisecond }},
		{"stall_grace_above_lease_ttl", func(c *Config) { c.StallGrace = 31 * time.Second }},
		{"max_telemetry_age_zero", func(c *Config) { c.MaxTelemetryAge = 0 }},
		{"max_telemetry_age_negative", func(c *Config) { c.MaxTelemetryAge = -time.Second }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			cfg := DefaultConfig()
			tt.mutate(&cfg)
			require.Error(t, cfg.Validate())
		})
	}
}
