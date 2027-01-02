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

package loader

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"slices"

	"github.com/go-logr/logr"
	"k8s.io/apimachinery/pkg/util/sets"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
)

// ErrUnsupportedReload indicates that a candidate changes startup-only configuration.
var ErrUnsupportedReload = errors.New("unsupported configuration reload")

// Reload is a candidate configuration accepted for hot reload.
type Reload struct {
	Scheduler       *scheduling.Scheduler
	SchedulerConfig *scheduling.SchedulerConfig
	// SchedulingProfiles are the candidate's profiles with scheduling defaults applied.
	SchedulingProfiles []configapiv1.SchedulingProfile
	// Handle holds the plugin instances of this reload. Once the reload is
	// applied, pass it to the next BuildReload, which keeps each instance whose
	// parameters stay the same.
	Handle fwkplugin.Handle
	// Apply applies the new parameters of Reconfigurable plugins. Call it once,
	// right before the scheduler is swapped in.
	Apply func()
}

// BuildReload validates a candidate against startup configuration and reuses
// the plugins of handle, which is the startup handle or the Handle of the last
// applied reload. Outside schedulingProfiles, only the parameters of two kinds
// of plugins may change: those that implement fwkplugin.Reconfigurable, and
// those registered with fwkplugin.RegisterRebuildable, which the new scheduler
// gets as new instances.
func BuildReload(
	configBytes []byte,
	startupSource *configapiv1.EndpointPickerConfig,
	startupProfiles []configapiv1.SchedulingProfile,
	handle fwkplugin.Handle,
	extraGates ...string,
) (*Reload, error) {
	if len(configBytes) == 0 {
		return nil, errors.New("configuration file is empty")
	}
	candidate, _, err := LoadRawConfig(configBytes, logr.Discard(), extraGates...)
	if err != nil {
		return nil, err
	}

	reconfigurable := reconfigurablePlugins(startupSource, handle)
	rebuildable, err := rebuildablePlugins(startupSource, handle)
	if err != nil {
		return nil, err
	}
	reloadable := sets.KeySet(reconfigurable).Union(rebuildable)
	if err := validateStaticReloadConfig(maskParameters(candidate, reloadable), maskParameters(startupSource, reloadable)); err != nil {
		return nil, err
	}
	apply, err := prepareReconfigure(candidate, reconfigurable)
	if err != nil {
		return nil, err
	}
	rebuilt, err := rebuildPlugins(candidate, startupSource, rebuildable, handle)
	if err != nil {
		return nil, err
	}
	if err := applySchedulingDefaultsForReload(candidate, startupProfiles, handle); err != nil {
		return nil, fmt.Errorf("scheduling defaults: %w", err)
	}
	if err := ensureSaturationDetectorWithRegistration(candidate, handle, handle.GetAllPluginsWithNames(), false); err != nil {
		return nil, fmt.Errorf("saturation detector defaults: %w", err)
	}
	if err := validateReloadProfileChanges(candidate.SchedulingProfiles, startupProfiles); err != nil {
		return nil, err
	}

	schedulerConfig, err := buildSchedulerConfig(candidate.SchedulingProfiles, rebuilt)
	if err != nil {
		return nil, err
	}
	return &Reload{Scheduler: scheduling.NewSchedulerWithConfig(schedulerConfig), SchedulerConfig: schedulerConfig, SchedulingProfiles: candidate.SchedulingProfiles, Handle: rebuilt, Apply: apply}, nil
}

// pluginSpecName is the name a plugin entry is registered under.
func pluginSpecName(spec configapiv1.PluginSpec) string {
	if spec.Name != "" {
		return spec.Name
	}
	return spec.Type
}

// reconfigurablePlugins returns the startup plugins, by name, whose instances
// implement fwkplugin.Reconfigurable.
func reconfigurablePlugins(startup *configapiv1.EndpointPickerConfig, handle fwkplugin.Handle) map[string]fwkplugin.Reconfigurable {
	found := map[string]fwkplugin.Reconfigurable{}
	for _, spec := range startup.Plugins {
		name := pluginSpecName(spec)
		if plugin, ok := handle.Plugin(name).(fwkplugin.Reconfigurable); ok {
			found[name] = plugin
		}
	}
	return found
}

// rebuildablePlugins returns the names of the startup plugins that a reload can
// replace with a new instance. It leaves out the plugins that another plugin
// references, because the other plugin would keep the startup instance.
func rebuildablePlugins(startup *configapiv1.EndpointPickerConfig, handle fwkplugin.Handle) (sets.Set[string], error) {
	rebuildable, referenced := sets.New[string](), sets.New[string]()
	for _, spec := range startup.Plugins {
		if fwkplugin.IsRebuildable(spec.Type) {
			rebuildable.Insert(pluginSpecName(spec))
		}
		dependencies, err := pluginDependencies(spec, handle)
		if err != nil {
			return nil, err
		}
		referenced.Insert(dependencies...)
	}
	return rebuildable.Difference(referenced), nil
}

// rebuildPlugins returns the handle of the next scheduler. It has a new instance
// of each rebuildable plugin whose parameters differ from those of its instance
// in handle. Both configs must hold the same plugins in the same order.
func rebuildPlugins(candidate, startup *configapiv1.EndpointPickerConfig, rebuildable sets.Set[string], handle fwkplugin.Handle) (*rebuiltHandle, error) {
	last, ok := handle.(*rebuiltHandle)
	if !ok {
		last = &rebuiltHandle{Handle: handle}
	}
	next := &rebuiltHandle{Handle: last.Handle, rebuilt: map[string]rebuiltPlugin{}}
	for i, spec := range candidate.Plugins {
		name := pluginSpecName(spec)
		if !rebuildable.Has(name) {
			continue
		}
		current, ok := last.rebuilt[name]
		if !ok {
			current = rebuiltPlugin{Plugin: handle.Plugin(name), parameters: startup.Plugins[i].Parameters}
		}
		unchanged, err := semanticallyEqual(spec.Parameters, current.parameters)
		if err != nil {
			return nil, fmt.Errorf("compare parameters of plugin '%s': %w", name, err)
		}
		if unchanged {
			next.rebuilt[name] = current
			continue
		}
		plugin, err := fwkplugin.Registry[spec.Type](name, fwkplugin.StrictDecoder(spec.Parameters), handle)
		if err != nil {
			return nil, fmt.Errorf("plugin '%s' parameters: %w", name, err)
		}
		// Producers are created and ordered for the startup data dependencies.
		if !slices.EqualFunc(dataKeys(plugin), dataKeys(current.Plugin), sets.Set[fwkplugin.DataKey].Equal) {
			return nil, fmt.Errorf("%w: plugin '%s' would consume or produce other data", ErrUnsupportedReload, name)
		}
		next.rebuilt[name] = rebuiltPlugin{Plugin: plugin, parameters: spec.Parameters}
	}
	return next, nil
}

// dataKeys returns the data keys that plugin requires, optionally consumes, and
// produces.
func dataKeys(plugin fwkplugin.Plugin) []sets.Set[fwkplugin.DataKey] {
	var consumed fwkplugin.DataDependencies
	if consumer, ok := plugin.(fwkplugin.ConsumerPlugin); ok {
		consumed = consumer.Consumes()
	}
	var produced map[fwkplugin.DataKey]any
	if producer, ok := plugin.(fwkplugin.ProducerPlugin); ok {
		produced = producer.Produces()
	}
	return []sets.Set[fwkplugin.DataKey]{sets.KeySet(consumed.Required), sets.KeySet(consumed.Optional), sets.KeySet(produced)}
}

// rebuiltHandle returns the current instance of each rebuildable plugin in place
// of the startup instance, which the embedded handle holds.
type rebuiltHandle struct {
	fwkplugin.Handle
	rebuilt map[string]rebuiltPlugin
}

// rebuiltPlugin is a plugin instance and the parameters that it was built with.
type rebuiltPlugin struct {
	fwkplugin.Plugin
	parameters json.RawMessage
}

func (h *rebuiltHandle) Plugin(name string) fwkplugin.Plugin {
	if current, ok := h.rebuilt[name]; ok {
		return current.Plugin
	}
	return h.Handle.Plugin(name)
}

// maskParameters returns a copy of cfg without the parameters of the named
// plugins, so comparing two configs ignores them.
func maskParameters(cfg *configapiv1.EndpointPickerConfig, names sets.Set[string]) *configapiv1.EndpointPickerConfig {
	masked := cfg.DeepCopy()
	for i := range masked.Plugins {
		if names.Has(pluginSpecName(masked.Plugins[i])) {
			masked.Plugins[i].Parameters = nil
		}
	}
	return masked
}

// prepareReconfigure validates the candidate parameters of every
// Reconfigurable plugin and returns one function applying them all.
func prepareReconfigure(candidate *configapiv1.EndpointPickerConfig, plugins map[string]fwkplugin.Reconfigurable) (func(), error) {
	var applies []func()
	for _, spec := range candidate.Plugins {
		name := pluginSpecName(spec)
		plugin, ok := plugins[name]
		if !ok {
			continue
		}
		apply, err := plugin.PrepareReconfigure(fwkplugin.StrictDecoder(spec.Parameters))
		if err != nil {
			if errors.Is(err, fwkplugin.ErrStartupOnlyParameter) {
				return nil, fmt.Errorf("%w: plugin '%s': %w", ErrUnsupportedReload, name, err)
			}
			return nil, fmt.Errorf("plugin '%s' parameters: %w", name, err)
		}
		if apply != nil {
			applies = append(applies, apply)
		}
	}
	return func() {
		for _, apply := range applies {
			apply()
		}
	}, nil
}

func validateStaticReloadConfig(candidate, startupSource *configapiv1.EndpointPickerConfig) error {
	staticCandidate := candidate.DeepCopy()
	staticCandidate.SchedulingProfiles = nil
	staticStartup := startupSource.DeepCopy()
	staticStartup.SchedulingProfiles = nil
	equal, err := semanticallyEqual(staticCandidate, staticStartup)
	if err != nil {
		return fmt.Errorf("compare reload configuration: %w", err)
	}
	if !equal {
		return fmt.Errorf("%w: fields outside schedulingProfiles changed", ErrUnsupportedReload)
	}
	if len(candidate.SchedulingProfiles) == 0 && len(startupSource.SchedulingProfiles) != 0 {
		return fmt.Errorf("%w: scheduling profiles removed", ErrUnsupportedReload)
	}
	return nil
}

func validateReloadProfileChanges(candidateProfiles, startupProfiles []configapiv1.SchedulingProfile) error {
	wantNames := make(map[string]struct{}, len(startupProfiles))
	for _, profile := range startupProfiles {
		wantNames[profile.Name] = struct{}{}
	}
	candidateNames := make(map[string]struct{}, len(candidateProfiles))
	for i, profile := range candidateProfiles {
		if _, exists := candidateNames[profile.Name]; exists {
			return fmt.Errorf("schedulingProfiles[%d] has duplicate name '%s'", i, profile.Name)
		}
		candidateNames[profile.Name] = struct{}{}
	}
	if len(candidateNames) != len(wantNames) {
		return fmt.Errorf("%w: scheduling profile names changed", ErrUnsupportedReload)
	}
	for name := range candidateNames {
		if _, ok := wantNames[name]; !ok {
			return fmt.Errorf("%w: scheduling profile names changed", ErrUnsupportedReload)
		}
	}
	return nil
}

func applySchedulingDefaultsForReload(cfg *configapiv1.EndpointPickerConfig, startupProfiles []configapiv1.SchedulingProfile, handle fwkplugin.Handle) error {
	if len(cfg.SchedulingProfiles) == 0 {
		cfg.SchedulingProfiles = make([]configapiv1.SchedulingProfile, len(startupProfiles))
		for i := range startupProfiles {
			cfg.SchedulingProfiles[i] = *startupProfiles[i].DeepCopy()
		}
	}
	return ensureSchedulingLayerWithRegistration(cfg, handle, handle.GetAllPluginsWithNames(), false)
}

func semanticallyEqual(a, b any) (bool, error) {
	canonical := func(v any) (any, error) {
		data, err := json.Marshal(v)
		if err != nil {
			return nil, err
		}
		var value any
		decoder := json.NewDecoder(bytes.NewReader(data))
		decoder.UseNumber()
		if err := decoder.Decode(&value); err != nil {
			return nil, err
		}
		return value, nil
	}
	left, err := canonical(a)
	if err != nil {
		return false, err
	}
	right, err := canonical(b)
	if err != nil {
		return false, err
	}
	return reflect.DeepEqual(left, right), nil
}
