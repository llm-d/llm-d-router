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
	"errors"
	"fmt"
	"math"
	"time"

	"k8s.io/utils/ptr"
)

const (
	// MinControlInterval is the shortest allowed control loop period.
	MinControlInterval = 250 * time.Millisecond

	// DefaultControlInterval is the default period between control ticks.
	DefaultControlInterval = time.Second
	// DefaultMinLimit is the default hard floor on run-ahead concurrency.
	DefaultMinLimit int64 = 0
	// DefaultMaxLimit is the default hard ceiling on run-ahead concurrency.
	DefaultMaxLimit int64 = 16
	// DefaultPrefillMargin is the default multiplier applied to decodeRate * prefillDuration.
	DefaultPrefillMargin = 1.5
	// DefaultKVLeaseTTL is the default KV lease TTL matching vLLM kv_lease_duration.
	DefaultKVLeaseTTL = 30 * time.Second
	// DefaultSafetyFactor is the default KV-lease ceiling headroom multiplier.
	DefaultSafetyFactor = 0.25
	// DefaultWarmupWindow is the default cold-start duration before active control begins.
	DefaultWarmupWindow = 10 * time.Second
	// DefaultMinSamples is the default minimum decode completions required before active control begins.
	DefaultMinSamples = 5
	// DefaultRateWindow is the default sliding window duration for decode completion rate.
	DefaultRateWindow = 30 * time.Second
	// MaxRateWindow is the maximum allowed sliding window duration for decode completion rate.
	MaxRateWindow = 10 * time.Minute
	// DefaultPrefillEWMAAlpha is the default EWMA smoothing weight for observed prefill duration.
	DefaultPrefillEWMAAlpha = 0.10
	// DefaultStallGrace is the default active zero-completion window before treating the pool as stalled.
	DefaultStallGrace = 5 * time.Second
	// DefaultMaxTelemetryAge is the default staleness threshold for scraped scalar samples.
	DefaultMaxTelemetryAge = 2 * time.Second
)

// Config holds parameters for the adaptive run-ahead controller.
type Config struct {
	ControlInterval  time.Duration `json:"controlInterval,omitempty" yaml:"controlInterval,omitempty"`
	MinLimit         int64         `json:"minLimit,omitempty" yaml:"minLimit,omitempty"`
	MaxLimit         *int64        `json:"maxLimit,omitempty" yaml:"maxLimit,omitempty"`
	StaticFallback   int64         `json:"staticFallback,omitempty" yaml:"staticFallback,omitempty"`
	PrefillMargin    float64       `json:"prefillMargin,omitempty" yaml:"prefillMargin,omitempty"`
	KVLeaseTTL       time.Duration `json:"kvLeaseTTL,omitempty" yaml:"kvLeaseTTL,omitempty"`
	SafetyFactor     float64       `json:"safetyFactor,omitempty" yaml:"safetyFactor,omitempty"`
	WarmupWindow     time.Duration `json:"warmupWindow,omitempty" yaml:"warmupWindow,omitempty"`
	MinSamples       int           `json:"minSamples,omitempty" yaml:"minSamples,omitempty"`
	RateWindow       time.Duration `json:"rateWindow,omitempty" yaml:"rateWindow,omitempty"`
	PrefillEWMAAlpha float64       `json:"prefillEWMAAlpha,omitempty" yaml:"prefillEWMAAlpha,omitempty"`
	StallGrace       time.Duration `json:"stallGrace,omitempty" yaml:"stallGrace,omitempty"`
	MaxTelemetryAge  time.Duration `json:"maxTelemetryAge,omitempty" yaml:"maxTelemetryAge,omitempty"`
}

// DefaultConfig returns a Config populated with the RFC defaults.
func DefaultConfig() Config {
	return Config{
		ControlInterval:  DefaultControlInterval,
		MinLimit:         DefaultMinLimit,
		MaxLimit:         ptr.To(DefaultMaxLimit),
		StaticFallback:   0,
		PrefillMargin:    DefaultPrefillMargin,
		KVLeaseTTL:       DefaultKVLeaseTTL,
		SafetyFactor:     DefaultSafetyFactor,
		WarmupWindow:     DefaultWarmupWindow,
		MinSamples:       DefaultMinSamples,
		RateWindow:       DefaultRateWindow,
		PrefillEWMAAlpha: DefaultPrefillEWMAAlpha,
		StallGrace:       DefaultStallGrace,
		MaxTelemetryAge:  DefaultMaxTelemetryAge,
	}
}

// ApplyDefaults populates unset fields with defaults without overwriting
// negative or NaN values, so Validate still rejects invalid input.
// MinLimit and StaticFallback are left untouched because 0 is a valid value for both.
// MaxLimit is defaulted only when nil so an explicit 0 pointer value is preserved.
func (c *Config) ApplyDefaults() {
	if c == nil {
		return
	}
	if c.ControlInterval == 0 {
		c.ControlInterval = DefaultControlInterval
	}
	if c.MaxLimit == nil {
		c.MaxLimit = ptr.To(DefaultMaxLimit)
	}
	if c.PrefillMargin == 0 {
		c.PrefillMargin = DefaultPrefillMargin
	}
	if c.KVLeaseTTL == 0 {
		c.KVLeaseTTL = DefaultKVLeaseTTL
	}
	if c.SafetyFactor == 0 {
		c.SafetyFactor = DefaultSafetyFactor
	}
	if c.WarmupWindow == 0 {
		c.WarmupWindow = DefaultWarmupWindow
	}
	if c.MinSamples == 0 {
		c.MinSamples = DefaultMinSamples
	}
	if c.RateWindow == 0 {
		c.RateWindow = DefaultRateWindow
	}
	if c.PrefillEWMAAlpha == 0 {
		c.PrefillEWMAAlpha = DefaultPrefillEWMAAlpha
	}
	if c.StallGrace == 0 {
		c.StallGrace = DefaultStallGrace
	}
	if c.MaxTelemetryAge == 0 {
		c.MaxTelemetryAge = DefaultMaxTelemetryAge
	}
}

// Validate checks all bounds and ordering constraints on Config.
func (c Config) Validate() error {
	var errs []error

	switch {
	case c.ControlInterval < 0:
		errs = append(errs, fmt.Errorf("controlInterval must not be negative, got %s", c.ControlInterval))
	case c.ControlInterval < MinControlInterval:
		errs = append(errs, fmt.Errorf("controlInterval must be at least %s, got %s", MinControlInterval, c.ControlInterval))
	}

	if c.MinLimit < 0 {
		errs = append(errs, fmt.Errorf("minLimit must be non-negative, got %d", c.MinLimit))
	}
	if c.StaticFallback < c.MinLimit {
		errs = append(errs, fmt.Errorf("staticFallback (%d) must be >= minLimit (%d)", c.StaticFallback, c.MinLimit))
	}
	if c.MaxLimit == nil {
		errs = append(errs, errors.New("maxLimit is required"))
	} else {
		if *c.MaxLimit > math.MaxInt32 {
			errs = append(errs, fmt.Errorf("maxLimit must be at most %d, got %d", math.MaxInt32, *c.MaxLimit))
		}
		if *c.MaxLimit < c.StaticFallback {
			errs = append(errs, fmt.Errorf("maxLimit (%d) must be >= staticFallback (%d)", *c.MaxLimit, c.StaticFallback))
		}
	}

	if !isFinite(c.PrefillMargin) || c.PrefillMargin < 1.0 {
		errs = append(errs, fmt.Errorf("prefillMargin must be finite and >= 1.0, got %v", c.PrefillMargin))
	}

	if c.KVLeaseTTL <= 0 {
		errs = append(errs, fmt.Errorf("kvLeaseTTL must be positive, got %s", c.KVLeaseTTL))
	}

	if !isFinite(c.SafetyFactor) || c.SafetyFactor <= 0 || c.SafetyFactor > 1 {
		errs = append(errs, fmt.Errorf("safetyFactor must be in (0, 1], got %v", c.SafetyFactor))
	}

	switch {
	case c.WarmupWindow < 0:
		errs = append(errs, fmt.Errorf("warmupWindow must not be negative, got %s", c.WarmupWindow))
	case c.WarmupWindow < c.ControlInterval:
		errs = append(errs, fmt.Errorf("warmupWindow (%s) must be >= controlInterval (%s)", c.WarmupWindow, c.ControlInterval))
	}

	if c.MinSamples < 1 {
		errs = append(errs, fmt.Errorf("minSamples must be at least 1, got %d", c.MinSamples))
	}

	switch {
	case c.RateWindow < 0:
		errs = append(errs, fmt.Errorf("rateWindow must not be negative, got %s", c.RateWindow))
	case c.RateWindow < c.ControlInterval:
		errs = append(errs, fmt.Errorf("rateWindow (%s) must be >= controlInterval (%s)", c.RateWindow, c.ControlInterval))
	case c.RateWindow > MaxRateWindow:
		errs = append(errs, fmt.Errorf("rateWindow (%s) must be <= %s", c.RateWindow, MaxRateWindow))
	}

	if !isFinite(c.PrefillEWMAAlpha) || c.PrefillEWMAAlpha <= 0 || c.PrefillEWMAAlpha > 1 {
		errs = append(errs, fmt.Errorf("prefillEWMAAlpha must be in (0, 1], got %v", c.PrefillEWMAAlpha))
	}

	switch {
	case c.StallGrace < 0:
		errs = append(errs, fmt.Errorf("stallGrace must not be negative, got %s", c.StallGrace))
	case c.StallGrace < c.ControlInterval:
		errs = append(errs, fmt.Errorf("stallGrace (%s) must be >= controlInterval (%s)", c.StallGrace, c.ControlInterval))
	case c.KVLeaseTTL > 0 && c.StallGrace > c.KVLeaseTTL:
		errs = append(errs, fmt.Errorf("stallGrace (%s) must be <= kvLeaseTTL (%s)", c.StallGrace, c.KVLeaseTTL))
	}

	if c.MaxTelemetryAge <= 0 {
		errs = append(errs, fmt.Errorf("maxTelemetryAge must be positive, got %s", c.MaxTelemetryAge))
	}

	return errors.Join(errs...)
}

func isFinite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}
