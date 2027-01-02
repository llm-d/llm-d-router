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

package plugin

import (
	"bytes"
	"encoding/json"
	"fmt"
	"sort"
)

// FactoryFunc is the definition of the factory functions that are used to instantiate plugins
// specified in a configuration. The framework provides a non-nil strict decoder
// (DisallowUnknownFields) over the plugin's raw parameters, using an empty JSON object
// ("{}") when the plugin has no parameters (e.g., as a default plugin or default producer).
// Factories that ignore parameters can take the decoder as `_ *json.Decoder`.
type FactoryFunc func(name string, parameters *json.Decoder, handle Handle) (Plugin, error)

// ConfigParserFunc is the definition of the functions that parse the parameters of plugins
// registered as having dependencies on other plugins. The framework provides a non-nil strict
// decoder (DisallowUnknownFields) over the plugin's raw parameters, using an empty JSON object
// ("{}") when no parameters are specified.
type ConfigParserFunc func(parameters *json.Decoder, handle Handle) (any, error)

// StrictDecoder returns a non-nil *json.Decoder configured with DisallowUnknownFields over
// raw. When raw is empty or whitespace-only, it decodes an empty JSON object ("{}") so
// factories can call Decode without nil-checking the decoder. The framework uses this when
// invoking factories so each plugin gets uniform strict parsing; tests use it to construct
// factory arguments without duplicating the decoder boilerplate.
func StrictDecoder(raw json.RawMessage) *json.Decoder {
	if len(bytes.TrimSpace(raw)) == 0 {
		raw = json.RawMessage("{}")
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	return dec
}

// Register registers a factory function for the given plugin type along with its stability level.
// Metadata recorded by an earlier registration of the same type, such as the
// KubernetesDiscovery mark or a deprecation, is kept.
func Register(pluginType string, stability StabilityLevel, factory FactoryFunc) {
	Registry[pluginType] = factory
	// Keep what an earlier registration of the type recorded, such as the
	// KubernetesDiscovery mark, so the helpers that call Register do not
	// clear it whatever order they run in.
	meta := RegistryMetadata[pluginType]
	meta.Type = pluginType
	meta.Stability = stability
	RegistryMetadata[pluginType] = meta
}

// RegisterAsDefaultProducer registers a factory for the given plugin type with an explicit
// stability level and records it as the default producer for the given data key.
func RegisterAsDefaultProducer(pluginType string, stability StabilityLevel, factory FactoryFunc, key DataKey) {
	Register(pluginType, stability, factory)
	DefaultProducerRegistry[key.String()] = pluginType
}

// RegisterWithPluginDependencies registers a factory for the given plugin type with an explicit
// stability level and records it as dependent on other plugins referenced in the configuration struct
// returned by the plugin's configuration parser function.
func RegisterWithPluginDependencies(pluginType string, stability StabilityLevel, factory FactoryFunc, parser ConfigParserFunc) {
	Register(pluginType, stability, factory)
	PluginsWithPluginDependencies[pluginType] = parser
}

// RegisterDeprecated registers a plugin factory function with stability and deprecation metadata.
func RegisterDeprecated(pluginType string, stability StabilityLevel, factory FactoryFunc, deprecatedIn, scheduledRemovalIn, replacementType string) {
	Register(pluginType, stability, factory)
	meta := RegistryMetadata[pluginType]
	meta.Deprecated = true
	meta.DeprecatedIn = deprecatedIn
	meta.ScheduledRemovalIn = scheduledRemovalIn
	meta.ReplacementType = replacementType
	RegistryMetadata[pluginType] = meta
}

// RegisterKubernetesDiscovery registers an endpoint discovery plugin whose
// endpoints come from Kubernetes objects. The plugin must watch those objects
// through datalayer notification sources it registers in RegisterDependencies,
// rather than through a client of its own. When the plugin is the configured
// discovery plugin, the EPP selects the run mode with a Kubernetes controller
// manager, which binds those sources, instead of the run mode without
// Kubernetes.
func RegisterKubernetesDiscovery(pluginType string, stability StabilityLevel, factory FactoryFunc) {
	Register(pluginType, stability, factory)
	meta := RegistryMetadata[pluginType]
	meta.KubernetesDiscovery = true
	RegistryMetadata[pluginType] = meta
}

// IsKubernetesDiscovery reports whether pluginType was registered with
// RegisterKubernetesDiscovery. It returns false for unregistered types.
func IsKubernetesDiscovery(pluginType string) bool {
	return RegistryMetadata[pluginType].KubernetesDiscovery
}

// RegisterRebuildable registers a filter, scorer, or picker whose instances can
// be discarded: they hold no state that routing depends on, and the factory
// starts no goroutine. When the parameters of such a plugin change, config hot
// reload (--watch-config-file) gives the scheduler a new instance. Request hooks
// keep running on the startup instance, so they must depend only on the request
// and on the plugin's data keys, which a reload cannot change.
func RegisterRebuildable(pluginType string, stability StabilityLevel, factory FactoryFunc) {
	Register(pluginType, stability, factory)
	meta := RegistryMetadata[pluginType]
	meta.Rebuildable = true
	RegistryMetadata[pluginType] = meta
}

// IsRebuildable reports whether pluginType was registered with
// RegisterRebuildable. It returns false for unregistered types.
func IsRebuildable(pluginType string) bool {
	return RegistryMetadata[pluginType].Rebuildable
}

// GetPluginStability looks up the stability level of a registered plugin type.
// Returns StabilityStable by default for unregistered plugins.
func GetPluginStability(pluginType string) StabilityLevel {
	if meta, ok := RegistryMetadata[pluginType]; ok {
		return meta.Stability
	}
	return StabilityStable
}

// ValidatePluginStability inspects all plugins registered in the handle and returns an error
// if any plugin has Alpha stability when allowExperimentalPlugins is false.
func ValidatePluginStability(handle Handle, allowExperimentalPlugins bool) error {
	plugins := handle.GetAllPlugins()
	sort.Slice(plugins, func(i, j int) bool {
		return plugins[i].TypedName().Name < plugins[j].TypedName().Name
	})
	for _, p := range plugins {
		stability := GetPluginStability(p.TypedName().Type)
		if stability == StabilityAlpha && !allowExperimentalPlugins {
			return fmt.Errorf("plugin '%s' (type: '%s') has Alpha stability level, but command line flag --allow-experimental-plugins is not set", p.TypedName().Name, p.TypedName().Type)
		}
	}
	return nil
}

// Registry is a mapping from plugin type to Factory function.
var Registry = map[string]FactoryFunc{}

// RegistryMetadata maps a plugin type to its PluginMetadata.
var RegistryMetadata = map[string]PluginMetadata{}

// DefaultProducerRegistry maps a data key to the default producer plugin name (same as type).
// Populated via RegisterAsDefaultProducer.
var DefaultProducerRegistry = map[string]string{}

// PluginsWithPluginDependencies maps plugin types to their configuration parser function, used to determine plugin dependencies
var PluginsWithPluginDependencies = map[string]ConfigParserFunc{}
