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

	"github.com/go-logr/logr"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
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
	// Apply applies the new parameters of Reconfigurable plugins. Call it once,
	// right before the scheduler is swapped in.
	Apply func()
}

// BuildReload validates a candidate against startup configuration and reuses
// the existing plugin handle. Outside schedulingProfiles, only the parameters
// of plugins that implement fwkplugin.Reconfigurable may change.
func BuildReload(
	configBytes []byte,
	startupSource *configapiv1.EndpointPickerConfig,
	startupProfiles []configapiv1.SchedulingProfile,
	handle fwkplugin.Handle,
	reservers []fwksched.EndpointReserver,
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
	if err := validateStaticReloadConfig(maskParameters(candidate, reconfigurable), maskParameters(startupSource, reconfigurable)); err != nil {
		return nil, err
	}
	apply, err := prepareReconfigure(candidate, reconfigurable)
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

	schedulerConfig, err := buildSchedulerConfig(candidate.SchedulingProfiles, handle)
	if err != nil {
		return nil, err
	}
	// Wire the reservers exactly as the startup path does: without them a
	// reloaded scheduler would silently stop reserving picks (and any
	// scoreAtPick scorer would read load that no longer changes at pick
	// time).
	schedulerConfig.WithReservers(reservers)
	return &Reload{Scheduler: scheduling.NewSchedulerWithConfig(schedulerConfig), SchedulerConfig: schedulerConfig, SchedulingProfiles: candidate.SchedulingProfiles, Apply: apply}, nil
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

// maskParameters returns a copy of cfg without the parameters of the named
// plugins, so comparing two configs ignores them.
func maskParameters(cfg *configapiv1.EndpointPickerConfig, names map[string]fwkplugin.Reconfigurable) *configapiv1.EndpointPickerConfig {
	masked := cfg.DeepCopy()
	for i := range masked.Plugins {
		if _, ok := names[pluginSpecName(masked.Plugins[i])]; ok {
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

func semanticallyEqual(a, b *configapiv1.EndpointPickerConfig) (bool, error) {
	canonical := func(cfg *configapiv1.EndpointPickerConfig) (any, error) {
		data, err := json.Marshal(cfg)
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
