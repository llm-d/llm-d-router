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
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"

	"k8s.io/apimachinery/pkg/util/sets"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// validatePlugins validates the plugins section of the configuration file.
func validatePlugins(configuredPlugins []configapiv1.PluginSpec) error {
	pluginNames := sets.New[string]()
	for _, spec := range configuredPlugins {
		if spec.Type == "" {
			return fmt.Errorf("plugin '%s' is missing a type", spec.Name)
		}
		if pluginNames.Has(spec.Name) {
			return fmt.Errorf("duplicate plugin name '%s'", spec.Name)
		}
		pluginNames.Insert(spec.Name)

		_, ok := fwkplugin.Registry[spec.Type]
		if !ok {
			return fmt.Errorf("plugin type '%s' is not registered", spec.Type)
		}
	}
	return nil
}

// validateConfig performs a deep validation of the configuration integrity.
// It checks relationships between profiles, plugins, and feature gates.
func validateConfig(cfg *configapiv1.EndpointPickerConfig) error {
	if err := validateFeatureGates(cfg.FeatureGates); err != nil {
		return fmt.Errorf("feature gate validation failed: %w", err)
	}
	if err := validateSchedulingProfiles(cfg); err != nil {
		return fmt.Errorf("scheduling profile validation failed: %w", err)
	}
	if err := validateShadowProfiles(cfg); err != nil {
		return fmt.Errorf("shadow profile validation failed: %w", err)
	}
	if err := validateSaturationDetector(cfg); err != nil {
		return fmt.Errorf("saturation detector validation failed: %w", err)
	}
	if err := validateParsers(cfg); err != nil {
		return fmt.Errorf("parser validation failed: %w", err)
	}
	if err := validateDataProducers(cfg); err != nil {
		return fmt.Errorf("data producer validation failed: %w", err)
	}
	if err := validateMetrics(cfg); err != nil {
		return fmt.Errorf("metrics validation failed: %w", err)
	}
	if err := validateTrustedCallerAuth(cfg); err != nil {
		return fmt.Errorf("trusted caller auth validation failed: %w", err)
	}
	return nil
}

func validateTrustedCallerAuth(cfg *configapiv1.EndpointPickerConfig) error {
	if cfg.RequestHandler == nil || cfg.RequestHandler.TrustedCallerAuth == nil {
		return nil
	}
	auth := cfg.RequestHandler.TrustedCallerAuth
	if cfg.RequestHandler.BodyFieldsSanitizationPolicy == configapiv1.BodyFieldsSanitizationPolicyTrustCaller {
		return errors.New("requestHandler.trustedCallerAuth cannot be combined with bodyFieldsSanitizationPolicy: trustCaller")
	}
	if auth.SecretEnv == "" && auth.SecretFile == "" {
		return errors.New("requestHandler.trustedCallerAuth requires secretEnv or secretFile")
	}
	if auth.SecretEnv != "" && auth.SecretFile != "" {
		return errors.New("requestHandler.trustedCallerAuth secretEnv and secretFile are mutually exclusive")
	}
	if auth.MaxClockSkew != nil && auth.MaxClockSkew.Duration < reqcommon.MinTrustedCallerAuthMaxSkew {
		return fmt.Errorf("requestHandler.trustedCallerAuth.maxClockSkew must be at least %s, got %s",
			reqcommon.MinTrustedCallerAuthMaxSkew, auth.MaxClockSkew.Duration)
	}
	return nil
}

// validateMetrics validates the metrics section of the configuration file. A
// nil ladder was left out of the file and keeps its built-in edges; a present
// one is checked. The ladders are walked in a fixed order so a file with two
// invalid ladders always names the same one.
func validateMetrics(cfg *configapiv1.EndpointPickerConfig) error {
	if cfg.Metrics == nil {
		return nil
	}
	for _, ladder := range []struct {
		field string
		edges []float64
	}{
		{"requestTPOTBuckets", cfg.Metrics.RequestTPOTBuckets},
		{"requestITLBuckets", cfg.Metrics.RequestITLBuckets},
	} {
		if ladder.edges == nil {
			continue
		}
		if err := eppmetrics.ValidateHistogramBuckets(ladder.edges); err != nil {
			return fmt.Errorf("metrics.%s: %w", ladder.field, err)
		}
	}
	return nil
}

func validateParsers(cfg *configapiv1.EndpointPickerConfig) error {
	if cfg.RequestHandler == nil || len(cfg.RequestHandler.Parsers) == 0 {
		return nil
	}

	definedPlugins := sets.New[string]()
	for _, p := range cfg.Plugins {
		definedPlugins.Insert(p.Name)
	}

	for _, pc := range cfg.RequestHandler.Parsers {
		if !definedPlugins.Has(pc.PluginRef) {
			return fmt.Errorf("parser references undefined plugin '%s'", pc.PluginRef)
		}
	}

	return nil
}

func validateDataProducers(cfg *configapiv1.EndpointPickerConfig) error {
	if cfg.RequestHandler == nil || len(cfg.RequestHandler.DataProducers) == 0 {
		return nil
	}

	definedPlugins := sets.New[string]()
	for _, p := range cfg.Plugins {
		definedPlugins.Insert(p.Name)
	}

	seen := sets.New[string]()
	for _, dp := range cfg.RequestHandler.DataProducers {
		if !definedPlugins.Has(dp.PluginRef) {
			return fmt.Errorf("data producer references undefined plugin '%s'", dp.PluginRef)
		}
		if seen.Has(dp.PluginRef) {
			return fmt.Errorf("data producer '%s' is listed more than once", dp.PluginRef)
		}
		seen.Insert(dp.PluginRef)
	}

	return nil
}

func validateSaturationDetector(cfg *configapiv1.EndpointPickerConfig) error {
	if cfg.FlowControl == nil || cfg.FlowControl.SaturationDetector == nil {
		return nil
	}
	if cfg.FlowControl.SaturationDetector.PluginRef == "" {
		return errors.New("saturation detector plugin reference is empty")
	}

	definedPlugins := sets.New[string]()
	for _, p := range cfg.Plugins {
		definedPlugins.Insert(p.Name)
	}

	if !definedPlugins.Has(cfg.FlowControl.SaturationDetector.PluginRef) {
		return fmt.Errorf("saturation detector references undefined plugin '%s'", cfg.FlowControl.SaturationDetector.PluginRef)
	}

	return nil
}

func validateSchedulingProfiles(cfg *configapiv1.EndpointPickerConfig) error {
	definedPlugins := sets.New[string]()
	for _, p := range cfg.Plugins {
		definedPlugins.Insert(p.Name)
	}
	seenProfileNames := sets.New[string]()

	for i, profile := range cfg.SchedulingProfiles {
		if profile.Name == "" {
			return fmt.Errorf("schedulingProfiles[%d] is missing a name", i)
		}
		if seenProfileNames.Has(profile.Name) {
			return fmt.Errorf("schedulingProfiles[%d] has duplicate name '%s'", i, profile.Name)
		}
		seenProfileNames.Insert(profile.Name)

		for j, pluginRef := range profile.Plugins {
			if pluginRef.PluginRef == "" {
				return fmt.Errorf("schedulingProfiles[%s].plugins[%d] is missing a 'pluginRef'", profile.Name, j)
			}

			if !definedPlugins.Has(pluginRef.PluginRef) {
				return fmt.Errorf("schedulingProfiles[%s] references undefined plugin '%s'",
					profile.Name, pluginRef.PluginRef)
			}
		}
	}
	return nil
}

func validateShadowProfiles(cfg *configapiv1.EndpointPickerConfig) error {
	if len(cfg.ShadowProfiles) == 0 {
		return nil
	}

	definedPlugins := sets.New[string]()
	for _, p := range cfg.Plugins {
		definedPlugins.Insert(p.Name)
	}
	primaryProfiles := sets.New[string]()
	for _, profile := range cfg.SchedulingProfiles {
		primaryProfiles.Insert(profile.Name)
	}
	seenShadowNames := sets.New[string]()

	for i, profile := range cfg.ShadowProfiles {
		if profile.Name == "" {
			return fmt.Errorf("shadowProfiles[%d] is missing a name", i)
		}
		if seenShadowNames.Has(profile.Name) {
			return fmt.Errorf("shadowProfiles[%d] has duplicate name '%s'", i, profile.Name)
		}
		if primaryProfiles.Has(profile.Name) {
			return fmt.Errorf("shadowProfiles[%d] name '%s' conflicts with a primary scheduling profile", i, profile.Name)
		}
		seenShadowNames.Insert(profile.Name)

		if profile.TargetProfile == "" {
			return fmt.Errorf("shadowProfiles[%s] is missing a 'targetProfile'", profile.Name)
		}
		if !primaryProfiles.Has(profile.TargetProfile) {
			return fmt.Errorf("shadowProfiles[%s] references undefined targetProfile '%s'",
				profile.Name, profile.TargetProfile)
		}
		if math.IsNaN(profile.SampleRate) || profile.SampleRate < 0 || profile.SampleRate > 1 {
			return fmt.Errorf("shadowProfiles[%s].sampleRate must be in [0.0, 1.0], got %v",
				profile.Name, profile.SampleRate)
		}

		for j, pluginRef := range profile.Plugins {
			if pluginRef.PluginRef == "" {
				return fmt.Errorf("shadowProfiles[%s].plugins[%d] is missing a 'pluginRef'", profile.Name, j)
			}
			if !definedPlugins.Has(pluginRef.PluginRef) {
				return fmt.Errorf("shadowProfiles[%s] references undefined plugin '%s'",
					profile.Name, pluginRef.PluginRef)
			}
		}
	}
	return nil
}

func validateFeatureGates(gates configapiv1.FeatureGates) error {
	if gates == nil {
		return nil
	}

	registeredFeatureGatesMu.RLock()
	defer registeredFeatureGatesMu.RUnlock()
	for _, gate := range gates {
		parts := strings.Split(gate, "=")
		if _, ok := registeredFeatureGates[parts[0]]; !ok {
			return fmt.Errorf("feature gate '%s' is unknown or unregistered", parts[0])
		}
		if len(parts) > 1 {
			_, err := strconv.ParseBool(strings.ToLower(strings.TrimSpace(parts[1])))
			if err != nil {
				return fmt.Errorf("%s is not a valid value for the feature gate %s (error: %w)", parts[1], parts[0], err)
			}
		}
	}

	return nil
}
