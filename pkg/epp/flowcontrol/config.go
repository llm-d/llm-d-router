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

package flowcontrol

import (
	"context"
	"errors"
	"fmt"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/controller"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/registry"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

const FeatureGate = "flowControl"

// Config is the top-level configuration for the entire flow control module.
// It embeds the configurations for the controller and the registry, providing a single point of entry for validation
// and initialization.
type Config struct {
	Controller          *controller.Config
	Registry            *registry.Config
	UsageLimitPolicy    flowcontrol.UsageLimitPolicy
	BandSelectionPolicy flowcontrol.BandSelectionPolicy
	CrossReplica        controller.CrossReplicaConfig
	// DecodeOnlyAdmission is nil unless decodeOnlyAdmission is configured.
	DecodeOnlyAdmission *DecodeOnlyAdmission
}

// DecodeOnlyAdmission is the resolved decodeOnlyAdmission setting: which conditional-decode probes the admission
// controller marks as not needing prefill, so flow control can dispatch them while only prefill is saturated.
type DecodeOnlyAdmission struct {
	// ShortPromptTokens is the largest prompt of the short class. 0 disables the class.
	ShortPromptTokens int
	// NonCachedTokens is the prefix-based-pd-decider's threshold: the decider forwards a probe to the decode worker
	// when its prompt, or its uncached suffix on the chosen decode endpoint, is shorter.
	NonCachedTokens int
	// PromptTokens is the decider's promptTokens: when positive, it also forwards every prompt shorter than this.
	PromptTokens int
	// CacheHitMaxPromptTokens is the largest prompt of the cache-hit class. 0 disables the class.
	CacheHitMaxPromptTokens int
	// PrefixCache estimates the cached prefix for the cache-hit class. It is set when that class is enabled.
	PrefixCache PrefixCacheEstimator
}

// Validate reports a setting that cannot classify a probe correctly: a negative class bound, no class enabled, no
// positive nonCachedTokens, a short class the decider would not forward whatever the cache holds, or a cache-hit
// class without its estimator (or the reverse). The loader checks the same and more, against the configured plugins;
// Validate also guards configurations built in code.
func (d *DecodeOnlyAdmission) Validate() error {
	switch {
	case d.ShortPromptTokens < 0 || d.CacheHitMaxPromptTokens < 0:
		return fmt.Errorf("decodeOnlyAdmission: class bounds must not be negative, got shortPromptTokens %d and cacheHit.maxPromptTokens %d",
			d.ShortPromptTokens, d.CacheHitMaxPromptTokens)
	case d.ShortPromptTokens == 0 && d.CacheHitMaxPromptTokens == 0:
		return errors.New("decodeOnlyAdmission enables no class")
	case d.NonCachedTokens <= 0:
		return fmt.Errorf("decodeOnlyAdmission: nonCachedTokens must be positive, got %d", d.NonCachedTokens)
	case d.ShortPromptTokens >= max(d.NonCachedTokens, d.PromptTokens):
		return fmt.Errorf("decodeOnlyAdmission: shortPromptTokens (%d) must be below the larger of nonCachedTokens (%d) and promptTokens (%d)",
			d.ShortPromptTokens, d.NonCachedTokens, d.PromptTokens)
	case (d.CacheHitMaxPromptTokens > 0) != (d.PrefixCache != nil):
		return errors.New("decodeOnlyAdmission: the cache-hit class needs both cacheHit.maxPromptTokens and a prefix cache estimator")
	}
	return nil
}

// PrefixCacheEstimator estimates, without recording anything, how many tokens of a request's rendered prompt the
// best of the given endpoints holds in its prefix cache. The approximate prefix producer implements it.
type PrefixCacheEstimator interface {
	EstimateCachedTokens(ctx context.Context, request *scheduling.InferenceRequest, prompt *reqcommon.PromptTokens,
		endpoints []scheduling.Endpoint) int
}

func (c *Config) String() string {
	if c == nil {
		return "<nil>"
	}
	// Define a local type definition to prevent infinite recursion when calling Sprintf("%+v").
	// A new type definition inherits the struct fields but does not copy its methods,
	// bypassing the Stringer check and allowing a safe reflection-based field dump.
	type temp Config
	return fmt.Sprintf("%+v", temp(*c))
}

// NewConfig constructs a Config from pre-resolved components.
// All plugin resolution is performed by the config loader before calling this constructor.
func NewConfig(
	ctrl *controller.Config,
	reg *registry.Config,
	ulp flowcontrol.UsageLimitPolicy,
	bsp flowcontrol.BandSelectionPolicy,
) *Config {
	return &Config{
		Controller:          ctrl,
		Registry:            reg,
		UsageLimitPolicy:    ulp,
		BandSelectionPolicy: bsp,
	}
}
