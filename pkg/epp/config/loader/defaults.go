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
	"encoding/json"
	"errors"
	"fmt"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/sets"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/registry"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	extractormetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/utilization"
	inflightloadconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload/constants"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/passthrough"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/systemone"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmhttp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/single"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/endpointattribute"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
)

// DefaultScorerWeight is the weight used for scorers referenced in the configuration without explicit weights.
const DefaultScorerWeight = 1.0

var defaultScorerWeight = DefaultScorerWeight

// The default load scorers keep the instance names of the scorer types they
// replace, so scorer telemetry and pluginRefs stay the same.
const (
	defaultQueueScorerName   = "queue-scorer"
	defaultKVCacheScorerName = "kv-cache-utilization-scorer"
)

var (
	defaultQueueScorerParameters = fmt.Sprintf(
		`{"attributeKey":%q,"algorithm":{"type":%q,"normalization":{"adaptiveRange":{}}}}`,
		extractormetrics.WaitingQueueSizeKey, endpointattribute.AlgorithmLinearLowerIsBetter)
	defaultKVCacheScorerParameters = fmt.Sprintf(
		`{"attributeKey":%q,"algorithm":{"type":%q,"normalization":{"fixedRange":{"min":0,"max":1}}}}`,
		extractormetrics.KVCacheUsagePercentKey, endpointattribute.AlgorithmLinearLowerIsBetter)
)

func loadDefaultConfig() *configapiv1.EndpointPickerConfig {
	queueScorerWeight := 2.0
	kvCacheUtilizationScorerWeight := 2.0
	prefixCacheScorerWeight := 3.0
	return &configapiv1.EndpointPickerConfig{
		TypeMeta: metav1.TypeMeta{
			APIVersion: configapiv1.GroupVersion.String(),
			Kind:       "EndpointPickerConfig",
		},
		FeatureGates: []string{}, // Data layer is now enabled by default (no feature gate needed)
		Plugins: []configapiv1.PluginSpec{
			{
				Name:       defaultQueueScorerName,
				Type:       endpointattribute.EndpointAttributeScorerType,
				Parameters: json.RawMessage(defaultQueueScorerParameters),
			},
			{
				Name:       defaultKVCacheScorerName,
				Type:       endpointattribute.EndpointAttributeScorerType,
				Parameters: json.RawMessage(defaultKVCacheScorerParameters),
			},
			{
				Type: prefix.PrefixCacheScorerPluginType,
			},
			{
				Type: sourcemetrics.MetricsDataSourceType,
			},
			{
				Type: extractormetrics.MetricsExtractorType,
			},
		},
		SchedulingProfiles: []configapiv1.SchedulingProfile{
			{
				Name: "default",
				Plugins: []configapiv1.SchedulingPlugin{
					{
						PluginRef: defaultQueueScorerName,
						Weight:    &queueScorerWeight,
					},
					{
						PluginRef: defaultKVCacheScorerName,
						Weight:    &kvCacheUtilizationScorerWeight,
					},
					{
						PluginRef: prefix.PrefixCacheScorerPluginType,
						Weight:    &prefixCacheScorerWeight,
					},
				},
			},
		},
		DataLayer: &configapiv1.DataLayerConfig{
			Sources: []configapiv1.DataLayerSource{
				{
					PluginRef: sourcemetrics.MetricsDataSourceType,
					Extractors: []configapiv1.DataLayerExtractor{
						{PluginRef: extractormetrics.MetricsExtractorType},
					},
				},
			},
		},
	}
}

// applyStaticDefaults sanitizes the configuration object before plugin instantiation.
// It handles "Static" defaults: simple structural changes to the API object that do not require access to the plugin
// registry.
func applyStaticDefaults(cfg *configapiv1.EndpointPickerConfig) {
	for idx, pluginConfig := range cfg.Plugins {
		if pluginConfig.Name == "" {
			cfg.Plugins[idx].Name = pluginConfig.Type
		}
	}

	if cfg.FeatureGates == nil {
		cfg.FeatureGates = configapiv1.FeatureGates{}
	}
}

// applySystemDefaults injects required components that were omitted from the config.
// It handles "System" defaults: logic that requires inspecting instantiated plugins (via the handle) to ensure the
// system graph is complete.
func applySystemDefaults(cfg *configapiv1.EndpointPickerConfig, handle fwkplugin.Handle) error {
	allPlugins := handle.GetAllPluginsWithNames()
	if err := ensureSchedulingLayer(cfg, handle, allPlugins); err != nil {
		return fmt.Errorf("failed to apply scheduling system defaults: %w", err)
	}
	if err := ensureFlowControlLayer(cfg, handle, allPlugins); err != nil {
		return fmt.Errorf("failed to apply flow control system defaults: %w", err)
	}
	if err := ensureParsers(cfg, handle, allPlugins); err != nil {
		return fmt.Errorf("failed to apply parser defaults: %w", err)
	}
	if err := ensureSaturationDetector(cfg, handle, allPlugins); err != nil {
		return fmt.Errorf("failed to apply saturation detector defaults: %w", err)
	}
	if err := ensureDataLayer(cfg, handle, allPlugins); err != nil {
		return fmt.Errorf("failed to apply data layer defaults: %w", err)
	}
	return nil
}

// defaultProfileName names the profile ensureSchedulingLayer creates when the
// config defines none.
const defaultProfileName = "default"

// SchedulingProfileNames returns the profile names the config ends up with
// after InstantiateAndConfigure applies defaults.
func SchedulingProfileNames(cfg *configapiv1.EndpointPickerConfig) sets.Set[string] {
	if len(cfg.SchedulingProfiles) == 0 {
		return sets.New(defaultProfileName)
	}
	names := sets.New[string]()
	for _, profile := range cfg.SchedulingProfiles {
		names.Insert(profile.Name)
	}
	return names
}

// ensureSchedulingLayer guarantees that the scheduling subsystem is structurally complete.
// It ensures a valid profile exists and injects missing architectural components (like Pickers and ProfileHandlers) if
// they are not explicitly configured.
func ensureSchedulingLayer(
	cfg *configapiv1.EndpointPickerConfig,
	handle fwkplugin.Handle,
	allPlugins map[string]fwkplugin.Plugin,
) error {
	return ensureSchedulingLayerWithRegistration(cfg, handle, allPlugins, true)
}

func ensureSchedulingLayerWithRegistration(
	cfg *configapiv1.EndpointPickerConfig,
	handle fwkplugin.Handle,
	allPlugins map[string]fwkplugin.Plugin,
	registerDefaults bool,
) error {
	featureGates, err := loadFeatureConfig(cfg.FeatureGates)
	if err != nil {
		return fmt.Errorf("failed to load feature gates: %w", err)
	}
	shadowProfilesEnabled := featureGates[scheduling.ShadowProfilesFeatureGate]

	if len(cfg.SchedulingProfiles) == 0 {
		if len(cfg.ShadowProfiles) > 0 {
			return errors.New("schedulingProfiles must be specified when shadowProfiles is configured")
		}
		defaultProfile := configapiv1.SchedulingProfile{Name: defaultProfileName}
		// Auto-populate the default profile with all Filter, Scorer, and Picker plugins, in
		// configuration order since filters run in profile order.
		for _, spec := range cfg.Plugins {
			switch allPlugins[spec.Name].(type) {
			case fwksched.Filter, fwksched.Scorer, fwksched.Picker:
				defaultProfile.Plugins = append(defaultProfile.Plugins, configapiv1.SchedulingPlugin{PluginRef: spec.Name})
			}
		}
		cfg.SchedulingProfiles = []configapiv1.SchedulingProfile{defaultProfile}
	}

	// If there is only 1 profile and no handler is explicitly configured, use the SingleProfileHandler.
	if len(cfg.SchedulingProfiles) == 1 {
		hasHandler := false
		for _, p := range allPlugins {
			if _, ok := p.(fwksched.ProfileHandler); ok {
				hasHandler = true
				break
			}
		}
		if !hasHandler {
			if !registerDefaults {
				return errors.New("no startup profile handler is available")
			}
			if err := registerDefaultPlugin(cfg, handle, single.SingleProfileHandlerType); err != nil {
				return err
			}
		}
	}

	var defaultPicker string
	for i := range cfg.SchedulingProfiles {
		if err := ensureProfilePluginDefaults(&cfg.SchedulingProfiles[i].Plugins, cfg, handle, allPlugins, registerDefaults, &defaultPicker); err != nil {
			return err
		}
	}
	if shadowProfilesEnabled {
		for i := range cfg.ShadowProfiles {
			if err := ensureProfilePluginDefaults(&cfg.ShadowProfiles[i].Plugins, cfg, handle, allPlugins, registerDefaults, &defaultPicker); err != nil {
				return err
			}
		}
	}

	return nil
}

func ensureProfilePluginDefaults(
	plugins *[]configapiv1.SchedulingPlugin,
	cfg *configapiv1.EndpointPickerConfig,
	handle fwkplugin.Handle,
	allPlugins map[string]fwkplugin.Plugin,
	registerDefaults bool,
	defaultPicker *string,
) error {
	hasPicker := false
	for j, pluginRef := range *plugins {
		p := handle.Plugin(pluginRef.PluginRef)

		if _, ok := p.(fwksched.Scorer); ok && pluginRef.Weight == nil {
			(*plugins)[j].Weight = &defaultScorerWeight
		}

		if _, ok := p.(fwksched.Picker); ok {
			hasPicker = true
		}
	}

	if !hasPicker {
		if *defaultPicker == "" {
			name, err := defaultPickerName(cfg, handle, allPlugins, registerDefaults)
			if err != nil {
				return err
			}
			*defaultPicker = name
		}
		*plugins = append(*plugins, configapiv1.SchedulingPlugin{PluginRef: *defaultPicker})
	}
	return nil
}

// defaultPickerName returns the picker appended to profiles that list none:
// the first max-score-picker in configuration order, else the first picker in
// configuration order, else the system default max-score-picker.
func defaultPickerName(cfg *configapiv1.EndpointPickerConfig, handle fwkplugin.Handle, allPlugins map[string]fwkplugin.Plugin, registerDefaults bool) (string, error) {
	firstPicker := ""
	for _, spec := range cfg.Plugins {
		if _, ok := allPlugins[spec.Name].(fwksched.Picker); !ok {
			continue
		}
		if spec.Type == maxscore.MaxScorePickerType {
			return spec.Name, nil
		}
		if firstPicker == "" {
			firstPicker = spec.Name
		}
	}
	if firstPicker != "" {
		return firstPicker, nil
	}
	if !registerDefaults {
		if _, ok := allPlugins[maxscore.MaxScorePickerType].(fwksched.Picker); ok {
			return maxscore.MaxScorePickerType, nil
		}
		return "", errors.New("no startup picker is available")
	}
	if err := registerDefaultPlugin(cfg, handle, maxscore.MaxScorePickerType); err != nil {
		return "", err
	}
	return maxscore.MaxScorePickerType, nil
}

// ensureFlowControlLayer guarantees that the flow control subsystem is structurally complete.
func ensureFlowControlLayer(cfg *configapiv1.EndpointPickerConfig, handle fwkplugin.Handle, allPlugins map[string]fwkplugin.Plugin) error {
	if _, ok := allPlugins[registry.DefaultOrderingPolicyRef]; !ok {
		if err := registerDefaultPlugin(cfg, handle, registry.DefaultOrderingPolicyRef); err != nil {
			return err
		}
	}
	if _, ok := allPlugins[registry.DefaultFairnessPolicyRef]; !ok {
		if err := registerDefaultPlugin(cfg, handle, registry.DefaultFairnessPolicyRef); err != nil {
			return err
		}
	}
	if _, ok := allPlugins[registry.DefaultUsageLimitPolicyRef]; !ok {
		if err := registerDefaultPlugin(cfg, handle, registry.DefaultUsageLimitPolicyRef); err != nil {
			return err
		}
	}
	if _, ok := allPlugins[registry.DefaultBandSelectionPolicyRef]; !ok {
		if err := registerDefaultPlugin(cfg, handle, registry.DefaultBandSelectionPolicyRef); err != nil {
			return err
		}
	}
	return nil
}

// ensureParsers guarantees that at least one parser is configured.
// If no parsers are configured, the openAI, anthropic, vllmHTTP and systemone
// parsers are configured by default, followed by the passthrough parser for
// allowed paths none of them claims. The registry stops at the
// first parser claiming no paths.
func ensureParsers(
	cfg *configapiv1.EndpointPickerConfig,
	handle fwkplugin.Handle,
	allPlugins map[string]fwkplugin.Plugin,
) error {
	if cfg.RequestHandler == nil {
		cfg.RequestHandler = &configapiv1.RequestHandlerConfig{}
	}
	if len(cfg.RequestHandler.Parsers) == 0 {
		cfg.RequestHandler.Parsers = []configapiv1.ParserConfig{
			{PluginRef: openai.OpenAIParserType},
			{PluginRef: anthropic.AnthropicParserType},
			{PluginRef: vllmhttp.VllmHTTPParserType},
			{PluginRef: systemone.SystemOneParserType},
			{PluginRef: passthrough.PassthroughParserType},
		}
	}
	for _, pc := range cfg.RequestHandler.Parsers {
		if _, ok := allPlugins[pc.PluginRef]; !ok {
			if err := registerDefaultPlugin(cfg, handle, pc.PluginRef); err != nil {
				return err
			}
		}
	}
	return nil
}

// ensureSaturationDetector guarantees that saturation detector is configured.
// If the saturation detector is not set, the utilization detector is configured by default.
func ensureSaturationDetector(
	cfg *configapiv1.EndpointPickerConfig,
	handle fwkplugin.Handle,
	allPlugins map[string]fwkplugin.Plugin,
) error {
	return ensureSaturationDetectorWithRegistration(cfg, handle, allPlugins, true)
}

func ensureSaturationDetectorWithRegistration(
	cfg *configapiv1.EndpointPickerConfig,
	handle fwkplugin.Handle,
	allPlugins map[string]fwkplugin.Plugin,
	registerDefaults bool,
) error {
	if cfg.FlowControl == nil {
		cfg.FlowControl = &configapiv1.FlowControlConfig{}
	}
	sdConfig := cfg.FlowControl.SaturationDetector
	if sdConfig == nil {
		sdConfig = &configapiv1.SaturationDetectorConfig{
			PluginRef: utilization.UtilizationDetectorType,
		}
		cfg.FlowControl.SaturationDetector = sdConfig
	}
	if sdConfig.PluginRef == "" {
		sdConfig.PluginRef = utilization.UtilizationDetectorType
	}

	if registerDefaults && sdConfig.PluginRef == utilization.UtilizationDetectorType {
		if _, ok := allPlugins[sdConfig.PluginRef]; !ok {
			if err := registerDefaultPlugin(cfg, handle, utilization.UtilizationDetectorType); err != nil {
				return err
			}
		}
	}

	if registerDefaults {
		if err := ensureInFlightLoadProducer(cfg, handle, allPlugins, sdConfig.PluginRef); err != nil {
			return err
		}
	}

	if sd, ok := allPlugins[sdConfig.PluginRef]; ok {
		if _, isFilter := sd.(fwksched.Filter); isFilter {
			injectFilterIntoProfiles(cfg.SchedulingProfiles, sdConfig.PluginRef)
		}
	}
	return nil
}

// ensureInFlightLoadProducer makes sure that each utilization-detector flow control gates on,
// directly or as a child of a composite detector, has a producer for the InFlightLoad key it reads.
// The detector corrects its scraped queue depth for scrape lag only with InFlightLoad, which it
// consumes as optional, so no producer is created for it otherwise. A detector that reads the
// default key gets the default inflight-load-producer; one that names a producer the configuration
// does not define fails the load.
func ensureInFlightLoadProducer(
	cfg *configapiv1.EndpointPickerConfig,
	handle fwkplugin.Handle,
	allPlugins map[string]fwkplugin.Plugin,
	detectorRef string,
) error {
	featureGates, err := loadFeatureConfig(cfg.FeatureGates)
	if err != nil {
		return fmt.Errorf("failed to load feature gates: %w", err)
	}
	sd, ok := allPlugins[detectorRef]
	if !ok || !featureGates[flowcontrol.FeatureGate] {
		return nil
	}
	for _, detector := range utilizationDetectors(sd) {
		key, ok := inFlightLoadKey(detector)
		if !ok || isProduced(handle, key) {
			continue
		}
		// Only the default key has a default producer, and a plugin of another type configured
		// under the default name is kept rather than replaced.
		if key != attrconcurrency.InFlightLoadDataKey || handle.Plugin(inflightloadconstants.InFlightLoadProducerType) != nil {
			return fmt.Errorf("%s reads %s, which no configured plugin produces", detector.TypedName(), key)
		}
		if err := registerDefaultPlugin(cfg, handle, inflightloadconstants.InFlightLoadProducerType); err != nil {
			return err
		}
	}
	return nil
}

// childDetectors is implemented by a composite saturation detector.
type childDetectors interface {
	ChildDetectors() []fwkfc.SaturationDetector
}

// utilizationDetectors returns p when it is a utilization-detector, and the utilization-detectors
// among its children, at any depth, when it is a composite detector.
func utilizationDetectors(p fwkplugin.Plugin) []fwkplugin.Plugin {
	if p.TypedName().Type == utilization.UtilizationDetectorType {
		return []fwkplugin.Plugin{p}
	}
	var detectors []fwkplugin.Plugin
	if composite, ok := p.(childDetectors); ok {
		for _, child := range composite.ChildDetectors() {
			detectors = append(detectors, utilizationDetectors(child)...)
		}
	}
	return detectors
}

// inFlightLoadKey returns the InFlightLoad key p consumes as optional, under whichever producer
// name p is configured to read.
func inFlightLoadKey(p fwkplugin.Plugin) (fwkplugin.DataKey, bool) {
	consumer, ok := p.(fwkplugin.ConsumerPlugin)
	if !ok {
		return fwkplugin.DataKey{}, false
	}
	for key := range consumer.Consumes().Optional {
		if key.WithNonEmptyProducerName(inflightloadconstants.InFlightLoadProducerType) == attrconcurrency.InFlightLoadDataKey {
			return key, true
		}
	}
	return fwkplugin.DataKey{}, false
}

func isProduced(handle fwkplugin.Handle, key fwkplugin.DataKey) bool {
	for _, p := range handle.GetAllPlugins() {
		if producer, ok := p.(fwkplugin.ProducerPlugin); ok {
			if _, ok := producer.Produces()[key]; ok {
				return true
			}
		}
	}
	return false
}

func injectFilterIntoProfiles(profiles []configapiv1.SchedulingProfile, pluginRef string) {
	for i := range profiles {
		found := false
		for _, p := range profiles[i].Plugins {
			if p.PluginRef == pluginRef {
				found = true
				break
			}
		}
		if !found {
			profiles[i].Plugins = append(profiles[i].Plugins, configapiv1.SchedulingPlugin{PluginRef: pluginRef})
		}
	}
}

// ensureDataLayer additively injects the default metrics source and extractor unless opted out.
// Unlike other ensureXxx functions, it checks for explicit opt-out via InjectDefaults and avoids
// double-injection when a metrics source (pod or multi-cluster) is already in a user-supplied config.
func ensureDataLayer(cfg *configapiv1.EndpointPickerConfig, handle fwkplugin.Handle, allPlugins map[string]fwkplugin.Plugin) error {
	if cfg.DataLayer != nil && cfg.DataLayer.InjectDefaults != nil && !*cfg.DataLayer.InjectDefaults {
		return nil
	}
	if cfg.DataLayer != nil && (hasSourceOfType(cfg.DataLayer, handle, sourcemetrics.MetricsDataSourceType) ||
		hasSourceOfType(cfg.DataLayer, handle, sourcemetrics.MultiClusterMetricsDataSourceType)) {
		return nil
	}

	if _, ok := allPlugins[sourcemetrics.MetricsDataSourceType]; !ok {
		if err := registerDefaultPlugin(cfg, handle, sourcemetrics.MetricsDataSourceType); err != nil {
			return err
		}
	}
	if _, ok := allPlugins[extractormetrics.MetricsExtractorType]; !ok {
		if err := registerDefaultPlugin(cfg, handle, extractormetrics.MetricsExtractorType); err != nil {
			return err
		}
	}

	if cfg.DataLayer == nil {
		cfg.DataLayer = &configapiv1.DataLayerConfig{}
	}
	cfg.DataLayer.Sources = append(cfg.DataLayer.Sources, configapiv1.DataLayerSource{
		PluginRef: sourcemetrics.MetricsDataSourceType,
		Extractors: []configapiv1.DataLayerExtractor{{
			PluginRef: extractormetrics.MetricsExtractorType,
		}},
	})

	return nil
}

func hasSourceOfType(dl *configapiv1.DataLayerConfig, handle fwkplugin.Handle, pluginType string) bool {
	for _, s := range dl.Sources {
		if p := handle.Plugin(s.PluginRef); p != nil && p.TypedName().Type == pluginType {
			return true
		}
	}
	return false
}

// registerDefaultPlugin instantiates a plugin with empty configuration (defaults) and adds it to both the handle and
// the config spec.
func registerDefaultPlugin(
	cfg *configapiv1.EndpointPickerConfig,
	handle fwkplugin.Handle,
	pluginType string,
) error {
	name := pluginType
	factory, ok := fwkplugin.Registry[pluginType]
	if !ok {
		return fmt.Errorf("plugin type '%s' not found in registry", pluginType)
	}

	plugin, err := factory(name, fwkplugin.StrictDecoder(nil), handle) // default plugins have no parameters
	if err != nil {
		return fmt.Errorf("failed to instantiate default plugin '%s': %w", name, err)
	}

	handle.AddPlugin(name, plugin)
	cfg.Plugins = append(cfg.Plugins, configapiv1.PluginSpec{
		Name: name,
		Type: pluginType,
	})

	return nil
}
