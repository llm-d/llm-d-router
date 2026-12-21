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
	"slices"
	"strconv"
	"strings"

	"k8s.io/apimachinery/pkg/util/sets"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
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
	featureGates, err := loadFeatureConfig(cfg.FeatureGates)
	if err != nil {
		return fmt.Errorf("failed to load feature gates: %w", err)
	}
	if err := validateSchedulingProfiles(cfg); err != nil {
		return fmt.Errorf("scheduling profile validation failed: %w", err)
	}
	if featureGates[scheduling.ShadowProfilesFeatureGate] {
		if err := validateShadowProfiles(cfg); err != nil {
			return fmt.Errorf("shadow profile validation failed: %w", err)
		}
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

// validateShadowProfilePlugins rejects shadow-only plugins that implement
// request-handling hooks or require DataKeys not already produced or required
// by the primary path. Plugins shared with schedulingProfiles, requestHandler,
// flowControl, or dataLayer are allowed because they already run for live traffic.
func validateShadowProfilePlugins(cfg *configapiv1.EndpointPickerConfig, handle fwkplugin.Handle) error {
	if len(cfg.ShadowProfiles) == 0 {
		return nil
	}

	pluginsByName := handle.GetAllPluginsWithNames()
	primaryRefs, err := collectPrimaryPluginRefs(cfg, handle, pluginsByName)
	if err != nil {
		return err
	}

	shadowOnly := sets.New[string]()
	for _, profile := range cfg.ShadowProfiles {
		for _, pluginRef := range profile.Plugins {
			if !primaryRefs.Has(pluginRef.PluginRef) {
				shadowOnly.Insert(pluginRef.PluginRef)
			}
		}
	}
	if shadowOnly.Len() == 0 {
		return nil
	}

	primaryAvailableKeys := sets.New[fwkplugin.DataKey]()
	for name, p := range pluginsByName {
		if shadowOnly.Has(name) {
			continue
		}
		if producer, ok := p.(fwkplugin.ProducerPlugin); ok {
			for key := range producer.Produces() {
				primaryAvailableKeys.Insert(key)
			}
		}
		if consumer, ok := p.(fwkplugin.ConsumerPlugin); ok {
			for key := range consumer.Consumes().Required {
				primaryAvailableKeys.Insert(key)
			}
		}
	}
	if cfg.DataLayer != nil {
		for _, src := range cfg.DataLayer.Sources {
			if src.PluginRef != "" {
				primaryAvailableKeys.Insert(fwkdl.PollStatusDataKey(src.PluginRef))
			}
		}
	}

	for _, profile := range cfg.ShadowProfiles {
		for _, pluginRef := range profile.Plugins {
			if !shadowOnly.Has(pluginRef.PluginRef) {
				continue
			}
			p := pluginsByName[pluginRef.PluginRef]
			if p == nil {
				continue
			}
			if implementsRequestControlHook(p) {
				return fmt.Errorf(
					"shadowProfiles[%s]: shadow-only plugin '%s' implements request-handling hooks; share it with a primary section or use a stateless scheduling plugin",
					profile.Name, pluginRef.PluginRef,
				)
			}
			if consumer, ok := p.(fwkplugin.ConsumerPlugin); ok {
				var missing []string
				for key := range consumer.Consumes().Required {
					if !primaryAvailableKeys.Has(key) {
						missing = append(missing, key.String())
					}
				}
				if len(missing) > 0 {
					slices.Sort(missing)
					return fmt.Errorf(
						"shadowProfiles[%s]: shadow-only plugin '%s' requires data key '%s' not produced or required by any primary plugin",
						profile.Name, pluginRef.PluginRef, missing[0],
					)
				}
			}
		}
	}
	return nil
}

func collectPrimaryPluginRefs(
	cfg *configapiv1.EndpointPickerConfig,
	handle fwkplugin.Handle,
	pluginsByName map[string]fwkplugin.Plugin,
) (sets.Set[string], error) {
	refs := sets.New[string]()
	add := func(name string) {
		if name != "" {
			refs.Insert(name)
		}
	}

	for _, profile := range cfg.SchedulingProfiles {
		for _, pluginRef := range profile.Plugins {
			add(pluginRef.PluginRef)
		}
	}
	if cfg.RequestHandler != nil {
		for _, parser := range cfg.RequestHandler.Parsers {
			add(parser.PluginRef)
		}
		for _, producer := range cfg.RequestHandler.DataProducers {
			add(producer.PluginRef)
		}
	}
	if cfg.FlowControl != nil {
		add(cfg.FlowControl.UsageLimitPolicyPluginRef)
		add(cfg.FlowControl.BandSelectionPolicyPluginRef)
		if cfg.FlowControl.SaturationDetector != nil {
			add(cfg.FlowControl.SaturationDetector.PluginRef)
		}
		addPriorityBandRefs := func(band *configapiv1.PriorityBandConfig) {
			if band == nil {
				return
			}
			add(band.FairnessPolicyRef)
			add(band.OrderingPolicyRef)
		}
		addPriorityBandRefs(cfg.FlowControl.DefaultPriorityBand)
		addPriorityBandRefs(cfg.FlowControl.DefaultNegativePriorityBand)
		for i := range cfg.FlowControl.PriorityBands {
			addPriorityBandRefs(&cfg.FlowControl.PriorityBands[i])
		}
		if cfg.FlowControl.CrossReplica != nil {
			add(cfg.FlowControl.CrossReplica.SyncerPluginRef)
		}
	}
	if cfg.DataLayer != nil {
		for _, src := range cfg.DataLayer.Sources {
			add(src.PluginRef)
			for _, ext := range src.Extractors {
				add(ext.PluginRef)
			}
		}
		if cfg.DataLayer.Discovery != nil {
			if cfg.DataLayer.Discovery.Endpoints != nil {
				add(cfg.DataLayer.Discovery.Endpoints.PluginRef)
			}
			if cfg.DataLayer.Discovery.Peers != nil {
				add(cfg.DataLayer.Discovery.Peers.PluginRef)
			}
		}
		if cfg.DataLayer.CrossReplica != nil {
			add(cfg.DataLayer.CrossReplica.SyncerPluginRef)
		}
	}
	for name, p := range pluginsByName {
		if _, ok := p.(fwksched.ProfileHandler); ok {
			add(name)
		}
	}

	specByName := make(map[string]configapiv1.PluginSpec, len(cfg.Plugins))
	for _, spec := range cfg.Plugins {
		specByName[spec.Name] = spec
	}
	queue := refs.UnsortedList()
	for len(queue) > 0 {
		name := queue[0]
		queue = queue[1:]
		spec, ok := specByName[name]
		if !ok {
			continue
		}
		parserFunc, ok := fwkplugin.PluginsWithPluginDependencies[spec.Type]
		if !ok {
			continue
		}
		configStruct, err := parserFunc(fwkplugin.StrictDecoder(spec.Parameters), handle)
		if err != nil {
			return nil, fmt.Errorf("failed to parse plugin parameters for %s (type: %s): %w", spec.Name, spec.Type, err)
		}
		for _, dep := range findPluginDependencies(configStruct) {
			if dep != "" && !refs.Has(dep) {
				refs.Insert(dep)
				queue = append(queue, dep)
			}
		}
	}
	return refs, nil
}

func implementsRequestControlHook(p fwkplugin.Plugin) bool {
	switch p.(type) {
	case fwkrh.RequestHeaderProcessor,
		fwkrh.Responder,
		fwkrh.Screener,
		fwkrh.PreRequest,
		fwkrh.ResponseHeaderProcessor,
		fwkrh.ResponseBodyProcessor,
		fwkrh.DataProducer,
		fwkrh.Admitter:
		return true
	default:
		return false
	}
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
