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
	"maps"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/go-logr/logr"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/serializer"
	utilruntime "k8s.io/apimachinery/pkg/util/runtime"
	"k8s.io/apimachinery/pkg/util/sets"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	configapiv1alpha1 "github.com/llm-d/llm-d-router/apix/config/v1alpha1"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/config"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	inflightloadconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload/constants"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/single"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/util"
)

var (
	scheme                   = runtime.NewScheme()
	registeredFeatureGatesMu sync.RWMutex
	registeredFeatureGates   = make(map[string]bool)
)

func init() {
	utilruntime.Must(configapiv1.Install(scheme))
	// TODO: remove together with the v1alpha1 types.
	utilruntime.Must(configapiv1alpha1.Install(scheme))
}

// RegisterFeatureGate registers a feature gate name for validation purposes.
func RegisterFeatureGate(gate string, isEnabledByDefault bool) {
	registeredFeatureGatesMu.Lock()
	defer registeredFeatureGatesMu.Unlock()
	registeredFeatureGates[gate] = isEnabledByDefault
}

// LoadRawConfig parses the raw configuration bytes, applies initial defaults, and extracts feature gates.
// It does not instantiate plugins.
func LoadRawConfig(configBytes []byte, logger logr.Logger, extraGates ...string) (*configapiv1.EndpointPickerConfig, map[string]bool, error) {
	var rawConfig *configapiv1.EndpointPickerConfig
	var err error
	if len(configBytes) != 0 {
		rawConfig, err = decodeRawConfig(logger, configBytes)
		if err != nil {
			return nil, nil, err
		}

		logger.Info("Loaded raw configuration", "config", rawConfig.String())
	} else {
		logger.Info("A configuration wasn't specified. A default one is being used.")
		rawConfig = loadDefaultConfig()
		logger.Info("Default raw configuration used", "config", rawConfig.String())
	}

	applyStaticDefaults(rawConfig)

	// Appended after the config's own entries because loadFeatureConfig is last-wins,
	// so flag-supplied gates override file-supplied ones. This mutates rawConfig rather
	// than only the returned map: InstantiateAndConfigure and validateConfig each
	// re-derive gates from rawConfig.FeatureGates, and applying a gate to only one of
	// the three leaves the EPP inconsistent.
	if len(extraGates) > 0 {
		rawConfig.FeatureGates = append(rawConfig.FeatureGates, extraGates...)
		logger.Info("Applied feature gates from flags", "gates", extraGates)
	}

	// We validate gates early because they might dictate downstream loading logic.
	if err := validateFeatureGates(rawConfig.FeatureGates); err != nil {
		return nil, nil, fmt.Errorf("feature gate validation failed: %w", err)
	}

	featureConfig, err := loadFeatureConfig(rawConfig.FeatureGates)
	if err != nil {
		return nil, nil, fmt.Errorf("failed to load feature gates: %w", err)
	}

	return rawConfig, featureConfig, nil
}

// InstantiateAndConfigure performs the heavy lifting of plugin instantiation, system architecture injection, and
// scheduler construction.
func InstantiateAndConfigure(
	rawConfig *configapiv1.EndpointPickerConfig,
	handle fwkplugin.Handle,
	logger logr.Logger,
) (*config.Config, error) {
	if err := validatePlugins(rawConfig.Plugins); err != nil {
		return nil, fmt.Errorf("configuration validation failed: %w", err)
	}

	if err := instantiatePlugins(rawConfig.Plugins, handle, logger); err != nil {
		return nil, fmt.Errorf("plugin instantiation failed: %w", err)
	}

	if err := applySystemDefaults(rawConfig, handle); err != nil {
		return nil, fmt.Errorf("system default application failed: %w", err)
	}
	logger.Info("Instantiated all plugins and applied system defaults. Effective raw configuration", "config", rawConfig.String())

	if err := validateConfig(rawConfig); err != nil {
		return nil, fmt.Errorf("configuration validation failed: %w", err)
	}

	schedulerConfig, err := buildSchedulerConfig(rawConfig.SchedulingProfiles, handle)
	if err != nil {
		return nil, fmt.Errorf("scheduler config build failed: %w", err)
	}

	dataConfig, err := buildDataLayerConfig(rawConfig.DataLayer, handle)
	if err != nil {
		return nil, fmt.Errorf("data layer config build failed: %w", err)
	}
	if len(dataConfig.Sources) == 0 {
		logger.Info("No data sources configured; metrics collection is disabled")
	}
	warnStaleScrapeIntervals(handle, dataConfig, logger)

	featureGates, err := loadFeatureConfig(rawConfig.FeatureGates)
	if err != nil {
		return nil, fmt.Errorf("failed to load feature gates: %w", err)
	}

	var flowControlConfig *flowcontrol.Config
	if featureGates[flowcontrol.FeatureGate] {
		var err error
		flowControlConfig, err = buildFlowControlConfig(rawConfig.FlowControl, handle)
		if err != nil {
			return nil, fmt.Errorf("failed to load flow control config: %w", err)
		}
	} else if flowControlSettingsConfigured(rawConfig.FlowControl) {
		logger.Info("WARNING: the flowControl config section is set but the flowControl feature gate is disabled; its settings (other than saturationDetector) are ignored")
	}

	parserRegistry, err := buildParserRegistry(rawConfig.RequestHandler.Parsers, handle, logger)
	if err != nil {
		return nil, fmt.Errorf("parser registry build failed: %w", err)
	}
	httpPaths, err := reqcommon.NewHTTPPathAllowlist(rawConfig.RequestHandler.HTTPAllowedPaths)
	if err != nil {
		return nil, fmt.Errorf("requestHandler.httpAllowedPaths: %w", err)
	}
	parserRegistry.SetHTTPPathAllowlist(httpPaths)
	grpcMethods, err := reqcommon.NewGRPCMethodAllowlist(rawConfig.RequestHandler.GRPCAllowedMethods)
	if err != nil {
		return nil, fmt.Errorf("requestHandler.grpcAllowedMethods: %w", err)
	}
	parserRegistry.SetGRPCMethodAllowlist(grpcMethods)

	dataProducerPhases, err := buildDataProducerPhases(rawConfig.RequestHandler.DataProducers, handle)
	if err != nil {
		return nil, fmt.Errorf("data producer phases build failed: %w", err)
	}

	plugin, ok := handle.GetAllPluginsWithNames()[rawConfig.FlowControl.SaturationDetector.PluginRef]
	if !ok {
		return nil, fmt.Errorf("saturation detector plugin '%s' not found", rawConfig.FlowControl.SaturationDetector.PluginRef)
	}
	saturationDetector, ok := plugin.(fwkfc.SaturationDetector)
	if !ok {
		return nil, fmt.Errorf("plugin '%s' is not a fwkfc.SaturationDetector", rawConfig.FlowControl.SaturationDetector.PluginRef)
	}

	for name, p := range handle.GetAllPluginsWithNames() {
		guard, ok := p.(interface{ ProjectedAdmissionProducer() string })
		if !ok || guard.ProjectedAdmissionProducer() == "" {
			continue
		}
		detector := saturationDetector.TypedName().Name
		if wrapper, ok := saturationDetector.(childDetectors); ok && len(wrapper.ChildDetectors()) == 1 {
			detector = wrapper.ChildDetectors()[0].TypedName().Name
		}
		profiles := rawConfig.SchedulingProfiles
		if flowControlConfig == nil || detector != name || len(profiles) != 1 ||
			len(profiles[0].Plugins) == 0 || profiles[0].Plugins[0].PluginRef != name {
			return nil, fmt.Errorf("projected admission requires flowControl with %q as the sole detector and first plugin of one profile", name)
		}
		producer := handle.Plugin(guard.ProjectedAdmissionProducer())
		if producer == nil || producer.TypedName().Type != inflightloadconstants.InFlightLoadProducerType {
			return nil, fmt.Errorf("projected admission requires an explicit %s", inflightloadconstants.InFlightLoadProducerType)
		}
	}

	sanitizationPolicy := reqcommon.BodyFieldsSanitizationPolicy(rawConfig.RequestHandler.BodyFieldsSanitizationPolicy)
	if err := sanitizationPolicy.Validate(); err != nil {
		return nil, fmt.Errorf("requestHandler.bodyFieldsSanitizationPolicy: %w", err)
	}

	var trustedCallerAuth *reqcommon.TrustedCallerAuth
	if rawConfig.RequestHandler.TrustedCallerAuth != nil {
		var err error
		trustedCallerAuth, err = buildTrustedCallerAuth(rawConfig.RequestHandler.TrustedCallerAuth)
		if err != nil {
			return nil, fmt.Errorf("requestHandler.trustedCallerAuth: %w", err)
		}
	}

	return &config.Config{
		SchedulerConfig:              schedulerConfig,
		SaturationDetector:           saturationDetector,
		DataConfig:                   dataConfig,
		FlowControlConfig:            flowControlConfig,
		ParserRegistry:               parserRegistry,
		PropagatePriority:            rawConfig.RequestHandler.PropagatePriority,
		ComposeFairnessIDs:           rawConfig.RequestHandler.ComposeFairnessIDs,
		RequestStreamUsage:           rawConfig.RequestHandler.RequestStreamUsage,
		ForwardInputControlHeaders:   rawConfig.RequestHandler.ForwardInputControlHeaders,
		BodyFieldsSanitizationPolicy: sanitizationPolicy.Effective(),
		TrustedCallerAuth:            trustedCallerAuth,
		DataProducerPhases:           dataProducerPhases,
	}, nil
}

func buildTrustedCallerAuth(cfg *configapiv1.TrustedCallerAuthConfig) (*reqcommon.TrustedCallerAuth, error) {
	maxSkew := reqcommon.DefaultTrustedCallerAuthMaxSkew
	if cfg.MaxClockSkew != nil {
		maxSkew = cfg.MaxClockSkew.Duration
	}
	return reqcommon.NewTrustedCallerAuthFromConfig(cfg.SecretEnv, cfg.SecretFile, maxSkew)
}

// flowControlSettingsConfigured reports whether the flowControl config section carries settings
// beyond the saturation detector. The saturation detector is honored by the legacy admission path
// even when the flowControl feature gate is disabled, so it alone does not indicate ignored
// configuration.
func flowControlSettingsConfigured(fc *configapiv1.FlowControlConfig) bool {
	if fc == nil {
		return false
	}
	return fc.MaxBytes != nil || fc.MaxRequests != nil || fc.DefaultRequestTTL != nil ||
		fc.NoEndpointRequestTTL != nil || fc.DefaultPriorityBand != nil ||
		fc.DefaultNegativePriorityBand != nil || len(fc.PriorityBands) > 0 ||
		fc.UsageLimitPolicyPluginRef != "" || fc.BandSelectionPolicyPluginRef != "" ||
		fc.CrossReplica != nil
}

// decodeRawConfig decodes a configuration in any accepted apiVersion and returns
// it as v1, which is the only version the rest of the EPP reads. Configurations
// in an older apiVersion are converted and logged as deprecated.
func decodeRawConfig(logger logr.Logger, configBytes []byte) (*configapiv1.EndpointPickerConfig, error) {
	codecs := serializer.NewCodecFactory(scheme, serializer.EnableStrict)
	obj, gvk, err := codecs.UniversalDeserializer().Decode(configBytes, nil, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to decode configuration JSON/YAML: %w", err)
	}

	switch cfg := obj.(type) {
	case *configapiv1.EndpointPickerConfig:
		return cfg, nil
	case *configapiv1alpha1.EndpointPickerConfig:
		logger.Info("DEPRECATION: apiVersion "+gvk.GroupVersion().String()+"/EndpointPickerConfig is deprecated and is removed in a later release",
			"replacement", configapiv1.GroupVersion.String()+"/EndpointPickerConfig")
		return convertV1alpha1ToV1(logger, cfg), nil
	default:
		return nil, fmt.Errorf("unsupported configuration type %T for apiVersion %s", obj, gvk.GroupVersion())
	}
}

func instantiatePlugins(configuredPlugins []configapiv1.PluginSpec, handle fwkplugin.Handle, logger logr.Logger) error {
	orderedPlugins, err := buildPluginDAG(configuredPlugins, handle)
	if err != nil {
		return fmt.Errorf("failed to build plugin dependency graph: %w", err)
	}

	for _, spec := range orderedPlugins {

		if meta, ok := fwkplugin.RegistryMetadata[spec.Type]; ok && meta.Deprecated {
			kvs := []any{"plugin", spec.Name, "type", spec.Type}
			if meta.ReplacementType != "" {
				kvs = append(kvs, "replacement", meta.ReplacementType)
			}
			if meta.DeprecatedIn != "" {
				kvs = append(kvs, "deprecatedIn", meta.DeprecatedIn)
			}
			if meta.ScheduledRemovalIn != "" {
				kvs = append(kvs, "scheduledRemovalIn", meta.ScheduledRemovalIn)
			}
			logger.Info("DEPRECATION warning: plugin is deprecated", kvs...)
		}

		factory := fwkplugin.Registry[spec.Type]
		plugin, err := factory(spec.Name, fwkplugin.StrictDecoder(spec.Parameters), handle)
		if err != nil {
			return fmt.Errorf("failed to create plugin '%s' (type: %s): %w", spec.Name, spec.Type, err)
		}

		handle.AddPlugin(spec.Name, plugin)
	}

	return nil
}

func buildPluginDAG(configuredPlugins []configapiv1.PluginSpec, handle fwkplugin.Handle) ([]configapiv1.PluginSpec, error) {
	graph := map[string][]string{}
	pluginMap := map[string]configapiv1.PluginSpec{}
	orderedPlugins := []configapiv1.PluginSpec{}

	for _, spec := range configuredPlugins {
		if parserFunc, ok := fwkplugin.PluginsWithPluginDependencies[spec.Type]; !ok {
			// Add plugins that don't have dependencies to the graph
			graph[spec.Name] = []string{}
		} else {
			// Ignore extra fields.
			configStruct, err := parserFunc(fwkplugin.StrictDecoder(spec.Parameters), handle)
			if err != nil {
				return nil, fmt.Errorf("failed to parse plugin parameters for %s (type: %s): %w", spec.Name, spec.Type, err)
			}
			graph[spec.Name] = findPluginDependencies(configStruct)
		}
		pluginMap[spec.Name] = spec
	}

	sortedGraph, err := util.TopologicalSort(graph)
	if err != nil {
		return nil, err
	}

	for _, pluginName := range sortedGraph {
		if spec, ok := pluginMap[pluginName]; ok {
			orderedPlugins = append(orderedPlugins, spec)
		} else {
			return nil, fmt.Errorf("a plugin has a dependency on the unregistered plugin %s", pluginName)
		}
	}

	return orderedPlugins, nil
}

func findPluginDependencies(params any) []string {
	dependencies := []string{}

	theType := reflect.TypeOf(params)
	theValue := reflect.ValueOf(params)
	if theType.Kind() == reflect.Pointer {
		theType = theType.Elem()
		theValue = theValue.Elem()
	}
	if theType.Kind() == reflect.Struct {
		for idx := range theValue.NumField() {
			field := theType.Field(idx)
			value := theValue.Field(idx)
			if (value.Kind() == reflect.Pointer && value.IsNil()) || !field.IsExported() {
				continue
			}
			if (value.Kind() == reflect.Pointer && field.Type.Elem().Kind() != reflect.String) || value.Kind() == reflect.Struct {
				dependencies = append(dependencies, findPluginDependencies(value.Interface())...)
			} else {
				_, ok := field.Tag.Lookup("pluginRef")
				if ok {
					switch {
					case (value.Kind() == reflect.Slice || value.Kind() == reflect.Array) && field.Type.Elem().Kind() == reflect.String:
						for idx := range value.Len() {
							if dependency := value.Index(idx).String(); len(dependency) != 0 {
								dependencies = append(dependencies, dependency)
							}
						}
					case value.Kind() == reflect.String:
						if dependency := value.String(); len(dependency) != 0 {
							dependencies = append(dependencies, dependency)
						}
					case value.Kind() == reflect.Pointer && field.Type.Elem().Kind() == reflect.String:
						if dependency := value.Elem().String(); len(dependency) != 0 {
							dependencies = append(dependencies, dependency)
						}
					}
				}
			}
		}
	}
	return dependencies
}

func buildSchedulerConfig(
	configProfiles []configapiv1.SchedulingProfile,
	handle fwkplugin.Handle,
) (*scheduling.SchedulerConfig, error) {

	profiles := make(map[string]fwksched.SchedulerProfile)

	for _, cfgProfile := range configProfiles {
		fwProfile := scheduling.NewSchedulerProfile().WithName(cfgProfile.Name)

		// The reload path skips validateSchedulingProfiles, so duplicates are rejected here.
		seen := sets.New[string]()
		for _, pluginRef := range cfgProfile.Plugins {
			if seen.Has(pluginRef.PluginRef) {
				return nil, fmt.Errorf("schedulingProfiles[%s] lists plugin '%s' more than once",
					cfgProfile.Name, pluginRef.PluginRef)
			}
			seen.Insert(pluginRef.PluginRef)

			plugin := handle.Plugin(pluginRef.PluginRef)
			if plugin == nil { // Should be caught by validation, but defensive check.
				return nil, fmt.Errorf(
					"plugin '%s' referenced in profile '%s' not found in handle",
					pluginRef.PluginRef, cfgProfile.Name)
			}

			// Wrap Scorers with weights.
			if scorer, ok := plugin.(fwksched.Scorer); ok {
				weight := DefaultScorerWeight
				if pluginRef.Weight != nil {
					weight = *pluginRef.Weight
				}
				plugin = scheduling.NewWeightedScorer(scorer, weight)
			}

			if err := fwProfile.AddPlugins(plugin); err != nil {
				return nil, fmt.Errorf("failed to add plugin '%s' to profile '%s': %w", pluginRef.PluginRef, cfgProfile.Name, err)
			}
		}
		profiles[cfgProfile.Name] = fwProfile
	}

	var profileHandler fwksched.ProfileHandler
	for name, plugin := range handle.GetAllPluginsWithNames() {
		if ph, ok := plugin.(fwksched.ProfileHandler); ok {
			if profileHandler != nil {
				return nil, fmt.Errorf("multiple profile handlers found ('%s', '%s'); only one is allowed",
					profileHandler.TypedName().Name, name)
			}
			profileHandler = ph
		}
	}

	if profileHandler == nil {
		return nil, errors.New("no profile handler configured")
	}

	if profileHandler.TypedName().Type == single.SingleProfileHandlerType && len(profiles) > 1 {
		return nil, errors.New("SingleProfileHandler cannot support multiple scheduling profiles")
	}

	return scheduling.NewSchedulerConfig(profileHandler, profiles), nil
}

func loadFeatureConfig(gates configapiv1.FeatureGates) (map[string]bool, error) {
	registeredFeatureGatesMu.RLock()
	defer registeredFeatureGatesMu.RUnlock()
	config := make(map[string]bool, len(registeredFeatureGates))
	for gate, defaultValue := range registeredFeatureGates {
		config[gate] = defaultValue
	}
	for _, gate := range gates {
		value := true
		parts := strings.Split(gate, "=")
		if len(parts) > 1 {
			var err error
			value, err = strconv.ParseBool(strings.TrimSpace(strings.ToLower(parts[1])))
			if err != nil {
				return nil, err
			}
		}
		config[parts[0]] = value
	}
	return config, nil
}

// buildDataProducerPhases places each DataProducer listed in
// requestHandler.dataProducers in fwkrh.DataProducerPhaseRequestHandling,
// keyed by plugin name. datalayer.ResolveDataProducerPhases places the rest.
func buildDataProducerPhases(rawConfigs []configapiv1.DataProducerConfig, handle fwkplugin.Handle) (map[string]fwkrh.DataProducerPhase, error) {
	phases := make(map[string]fwkrh.DataProducerPhase, len(rawConfigs))
	allPlugins := handle.GetAllPluginsWithNames()
	for _, dp := range rawConfigs {
		plugin, ok := allPlugins[dp.PluginRef]
		if !ok {
			return nil, fmt.Errorf("the configured data producer %q is not loaded", dp.PluginRef)
		}
		if _, ok := plugin.(fwkrh.DataProducer); !ok {
			return nil, fmt.Errorf("the plugin %q is not a data producer plugin", dp.PluginRef)
		}
		phases[dp.PluginRef] = fwkrh.DataProducerPhaseRequestHandling
	}
	return phases, nil
}

func buildParserRegistry(rawParserConfigs []configapiv1.ParserConfig, handle fwkplugin.Handle, logger logr.Logger) (*parsing.ParserRegistry, error) {
	if len(rawParserConfigs) == 0 {
		return nil, errors.New("no parsers configured")
	}
	allPlugins := handle.GetAllPluginsWithNames()
	parsers := make([]fwkrh.Parser, 0, len(rawParserConfigs))
	for _, pc := range rawParserConfigs {
		plugin, ok := allPlugins[pc.PluginRef]
		if !ok {
			return nil, fmt.Errorf("the configured parser %q is not loaded", pc.PluginRef)
		}
		v, ok := plugin.(fwkrh.Parser)
		if !ok {
			return nil, fmt.Errorf("the plugin %q is not a parser plugin", pc.PluginRef)
		}
		parsers = append(parsers, v)
	}
	return parsing.NewParserRegistry(parsers, logger), nil
}

func buildDataLayerConfig(rawDataConfig *configapiv1.DataLayerConfig, handle fwkplugin.Handle) (*datalayer.Config, error) {
	cfg := datalayer.Config{
		Sources: []datalayer.DataSourceConfig{},
	}

	if rawDataConfig == nil { // metrics data collection not enabled and no additional configuration
		return &cfg, nil
	}

	if cr := rawDataConfig.CrossReplica; cr != nil {
		if ref := cr.SyncerPluginRef; ref != "" {
			syncer, ok := handle.Plugin(ref).(fwkdl.CrossReplicaSyncer)
			if !ok {
				return nil, fmt.Errorf("the plugin %s is not a fwkdl.CrossReplicaSyncer", ref)
			}
			cfg.Syncer = syncer
		}
		if iv := cr.SyncInterval; iv != nil {
			cfg.SyncInterval = iv.Duration
		}
		if timeout := cr.PublishTimeout; timeout != nil {
			if timeout.Duration <= 0 {
				return nil, fmt.Errorf("crossReplica.publishTimeout must be positive, got %s", timeout.Duration)
			}
			cfg.PublishTimeout = timeout.Duration
		}
	}

	for _, source := range rawDataConfig.Sources {
		if sourcePlugin, ok := handle.Plugin(source.PluginRef).(fwkdl.DataSource); ok {
			sourceConfig := datalayer.DataSourceConfig{
				Plugin:     sourcePlugin,
				Extractors: []fwkplugin.Plugin{},
			}
			for _, extractor := range source.Extractors {
				extractorPlugin := handle.Plugin(extractor.PluginRef)
				if extractorPlugin == nil {
					return nil, fmt.Errorf("the plugin %s is not registered", extractor.PluginRef)
				}
				sourceConfig.Extractors = append(sourceConfig.Extractors, extractorPlugin)
			}
			cfg.Sources = append(cfg.Sources, sourceConfig)
		} else {
			return nil, fmt.Errorf("the plugin %s is not a fwkdl.DataSource", source.PluginRef)
		}
	}
	if err := checkCoordination(cfg.Syncer, handle); err != nil {
		return nil, err
	}
	handle.SetCrossReplicaSyncer(cfg.Syncer)
	return &cfg, nil
}

// checkCoordination rejects a syncer that cannot serve GetOrSet when a
// configured plugin requires it, so the mismatch fails startup instead of
// every coordinated request.
func checkCoordination(syncer fwkdl.CrossReplicaSyncer, handle fwkplugin.Handle) error {
	checker, ok := syncer.(fwkdl.CoordinationChecker)
	if !ok {
		return nil
	}
	unsupported := checker.CheckCoordination()
	if unsupported == nil {
		return nil
	}
	plugins := handle.GetAllPluginsWithNames()
	for _, name := range slices.Sorted(maps.Keys(plugins)) {
		if consumer, ok := plugins[name].(fwkdl.CoordinationConsumer); ok && consumer.RequiresCoordination() {
			return fmt.Errorf("plugin %s requires request-level coordination, which cross-replica syncer %s does not provide: %w",
				name, syncer.TypedName().Name, unsupported)
		}
	}
	return nil
}
