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

package prefixcacheaware

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

// Config holds the parameters of the prefix-cache-aware admitter.
type Config struct {
	// SaturationDetectorRef names the saturation detector plugin that supplies the
	// pool saturation S, typically the concurrency-detector flow control already
	// uses. Any plugin that implements flowcontrol.SaturationDetector works. Required.
	SaturationDetectorRef string `json:"saturationDetectorRef" pluginRef:""`

	// ShedThreshold is T. Shedding starts when S >= T. Range (0, 1]. Required.
	ShedThreshold float64 `json:"shedThreshold,omitempty"`

	// MinHitRatio is H. While shedding, a request is admitted only if some
	// endpoint reports a prefix cache hit ratio >= H for it. Range [0, 1]. Required.
	MinHitRatio float64 `json:"minHitRatio,omitempty"`

	// MinUncachedTokens exempts small requests. A request whose smallest uncached
	// token count across the endpoints is below this value is never shed.
	// 0 disables the exemption. Default 0.
	MinUncachedTokens int64 `json:"minUncachedTokens,omitempty"`

	// SheddablePriorityBelow is the priority below which a request can be shed.
	// A request with priority >= this value is always admitted. Default 0, the
	// split the other admitters use.
	SheddablePriorityBelow int `json:"sheddablePriorityBelow,omitempty"`

	// ShedStatusCode is the HTTP status of a shed response: 429 (the code flow
	// control uses for a saturated pool, so clients see one kind of backpressure)
	// or 503. Default 429.
	ShedStatusCode int `json:"shedStatusCode,omitempty"`

	// PrefixMatchInfoProducerName selects the producer of PrefixCacheMatchInfo.
	// Empty uses the approximate prefix cache producer.
	PrefixMatchInfoProducerName string `json:"prefixMatchInfoProducerName,omitempty"`

	// InFlightLoadProducerName selects the producer of UncachedRequestTokens when
	// minUncachedTokens is set. Empty uses the in-flight load producer. The
	// detector's own keys are declared from the detector, under its producer name.
	InFlightLoadProducerName string `json:"inFlightLoadProducerName,omitempty"`

	// HoldMaxMs, when positive, holds cold requests instead of shedding them, for at
	// most this long. A request still held at the limit is admitted.
	HoldMaxMs int64 `json:"holdMaxMs,omitempty"`

	// HoldProbeIntervalMs is how often the head of the hold queue is re-checked.
	HoldProbeIntervalMs int64 `json:"holdProbeIntervalMs,omitempty"`

	// CoalesceTokens, when positive and hold is on, holds a cold request whose first
	// CoalesceTokens prompt tokens equal those of a cold request still in prefill.
	CoalesceTokens int `json:"coalesceTokens,omitempty"`

	// CoalesceGraceMs is how long followers wait after the leader's response ends, so
	// the engine's KV events reach the index first.
	CoalesceGraceMs int64 `json:"coalesceGraceMs,omitempty"`
}

// wireConfig is the JSON shape. ShedThreshold and MinHitRatio are pointers so an
// omitted field is distinct from an explicit zero.
type wireConfig struct {
	SaturationDetectorRef       string   `json:"saturationDetectorRef"`
	ShedThreshold               *float64 `json:"shedThreshold"`
	MinHitRatio                 *float64 `json:"minHitRatio"`
	MinUncachedTokens           int64    `json:"minUncachedTokens,omitempty"`
	SheddablePriorityBelow      int      `json:"sheddablePriorityBelow,omitempty"`
	ShedStatusCode              *int     `json:"shedStatusCode"`
	PrefixMatchInfoProducerName string   `json:"prefixMatchInfoProducerName,omitempty"`
	InFlightLoadProducerName    string   `json:"inFlightLoadProducerName,omitempty"`
	HoldMaxMs                   int64    `json:"holdMaxMs,omitempty"`
	HoldProbeIntervalMs         *int64   `json:"holdProbeIntervalMs"`
	CoalesceTokens              int      `json:"coalesceTokens,omitempty"`
	CoalesceGraceMs             *int64   `json:"coalesceGraceMs"`
}

func (c *Config) validate() error {
	if c.SaturationDetectorRef == "" {
		return errors.New("saturationDetectorRef is required")
	}
	if c.ShedThreshold <= 0 || c.ShedThreshold > 1.0 {
		return fmt.Errorf("shedThreshold must be in (0, 1], got %f", c.ShedThreshold)
	}
	if c.MinHitRatio < 0 || c.MinHitRatio > 1.0 {
		return fmt.Errorf("minHitRatio must be in [0, 1], got %f", c.MinHitRatio)
	}
	if c.MinUncachedTokens < 0 {
		return fmt.Errorf("minUncachedTokens must be >= 0, got %d", c.MinUncachedTokens)
	}
	if c.HoldMaxMs < 0 {
		return fmt.Errorf("holdMaxMs must be >= 0, got %d", c.HoldMaxMs)
	}
	if c.HoldMaxMs > 0 && c.HoldProbeIntervalMs <= 0 {
		return fmt.Errorf("holdProbeIntervalMs must be > 0 when holdMaxMs is set, got %d", c.HoldProbeIntervalMs)
	}
	if c.CoalesceTokens < 0 {
		return fmt.Errorf("coalesceTokens must be >= 0, got %d", c.CoalesceTokens)
	}
	if c.CoalesceTokens > 0 && c.HoldMaxMs == 0 {
		return errors.New("coalesceTokens requires holdMaxMs")
	}
	if c.CoalesceGraceMs < 0 {
		return fmt.Errorf("coalesceGraceMs must be >= 0, got %d", c.CoalesceGraceMs)
	}
	if _, err := c.errorCode(); err != nil {
		return err
	}
	return nil
}

// errorCode maps ShedStatusCode to the canonical error code the Director turns
// into that HTTP status.
func (c *Config) errorCode() (string, error) {
	switch c.ShedStatusCode {
	case http.StatusServiceUnavailable:
		return errcommon.ServiceUnavailable, nil
	case http.StatusTooManyRequests:
		return errcommon.ResourceExhausted, nil
	default:
		return "", fmt.Errorf("shedStatusCode must be 429 or 503, got %d", c.ShedStatusCode)
	}
}

// ConfigParser decodes and validates the parameters. It is registered with the
// plugin registry so the config loader instantiates the referenced detector
// before this admitter.
func ConfigParser(rawParameters *json.Decoder, _ fwkplugin.Handle) (any, error) {
	config := Config{ShedStatusCode: http.StatusTooManyRequests, HoldProbeIntervalMs: 20, CoalesceGraceMs: 50}
	if rawParameters != nil {
		var wire wireConfig
		if err := rawParameters.Decode(&wire); err != nil {
			return nil, fmt.Errorf("failed to unmarshal config: %w", err)
		}
		if wire.ShedThreshold == nil {
			return nil, errors.New("shedThreshold is required")
		}
		if wire.MinHitRatio == nil {
			return nil, errors.New("minHitRatio is required")
		}
		config.SaturationDetectorRef = wire.SaturationDetectorRef
		config.ShedThreshold = *wire.ShedThreshold
		config.MinHitRatio = *wire.MinHitRatio
		config.MinUncachedTokens = wire.MinUncachedTokens
		config.SheddablePriorityBelow = wire.SheddablePriorityBelow
		if wire.ShedStatusCode != nil {
			config.ShedStatusCode = *wire.ShedStatusCode
		}
		config.PrefixMatchInfoProducerName = wire.PrefixMatchInfoProducerName
		config.InFlightLoadProducerName = wire.InFlightLoadProducerName
		config.HoldMaxMs = wire.HoldMaxMs
		if wire.HoldProbeIntervalMs != nil {
			config.HoldProbeIntervalMs = *wire.HoldProbeIntervalMs
		}
		config.CoalesceTokens = wire.CoalesceTokens
		if wire.CoalesceGraceMs != nil {
			config.CoalesceGraceMs = *wire.CoalesceGraceMs
		}
	}
	if err := config.validate(); err != nil {
		return nil, fmt.Errorf("invalid config: %w", err)
	}
	return &config, nil
}
