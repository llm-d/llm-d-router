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

package runner

import (
	"errors"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

// Endpoint discovery is selected along two independent axes:
//
//   - discoverySource: where the endpoints come from: the Kubernetes Pod
//     discovery selected by --pool-name or --endpoint-selector, or the
//     EndpointDiscovery plugin referenced by
//     dataLayer.discovery.endpoints.pluginRef.
//   - runMode: whether the EPP runs under a Kubernetes controller manager.
//     It follows from what the discovery plugin needs, not from where the
//     plugin is configured.
//
// selectDiscovery resolves both once, and every startup path reads them from
// there.

// discoverySource identifies where the endpoint set comes from.
type discoverySource int

const (
	// discoverySourceUnknown is the zero value. selectDiscovery returns it
	// only together with an error.
	discoverySourceUnknown discoverySource = iota
	// discoverySourcePoolName discovers the Pods selected by the InferencePool
	// named by --pool-name.
	discoverySourcePoolName
	// discoverySourceEndpointSelector discovers the Pods matching
	// --endpoint-selector.
	discoverySourceEndpointSelector
	// discoverySourceConfig is the plugin referenced by
	// dataLayer.discovery.endpoints.pluginRef.
	discoverySourceConfig
)

// runMode is how the EPP runs.
type runMode int

const (
	// runModeUnknown is the zero value. selectDiscovery returns it only
	// together with an error.
	runModeUnknown runMode = iota
	// runModeK8s runs under a Kubernetes controller manager (see
	// setup), which provides leader election, the authenticated metrics
	// server, graceful drain, and the watches of data layer notification
	// sources.
	runModeK8s
	// runModeNonK8s runs without a controller manager or Kubernetes API
	// server (see runFileDiscovery). It serves discovery plugins that need no
	// Kubernetes objects, such as file-discovery.
	runModeNonK8s
)

// selectDiscovery returns the discovery source and run mode selected by the
// configuration and flags. A configured endpoint discovery plugin takes
// precedence and runs without a controller manager; one whose type is
// registered with RegisterKubernetesDiscovery is rejected. Otherwise the flags
// must select exactly one of --pool-name and --endpoint-selector. Run and
// validateConfig both call it, so they accept the same configurations.
func selectDiscovery(opts *runserver.Options, rawConfig *configapiv1.EndpointPickerConfig) (discoverySource, runMode, error) {
	if endpointDiscoveryConfigured(rawConfig) {
		if !kubernetesDiscoveryPlugin(rawConfig) {
			return discoverySourceConfig, runModeNonK8s, nil
		}
		if err := validateKubernetesDiscoveryPluginFlags(opts); err != nil {
			return discoverySourceUnknown, runModeUnknown, err
		}
		// Setup builds discovery only from --pool-name or --endpoint-selector,
		// and the check above rejects both flags for such a plugin, so setup
		// would ignore the plugin and have no discovery to run. No in-tree
		// plugin carries the mark, so this rejects only out-of-tree
		// registrations.
		return discoverySourceUnknown, runModeUnknown, errKubernetesDiscoveryPluginUnsupported
	}
	if err := validateKubernetesDiscoveryFlags(opts); err != nil {
		return discoverySourceUnknown, runModeUnknown, err
	}
	return flagDiscoverySource(opts), runModeK8s, nil
}

// errKubernetesDiscoveryPluginUnsupported is returned by selectDiscovery for a
// configured discovery plugin whose type is registered with
// RegisterKubernetesDiscovery.
var errKubernetesDiscoveryPluginUnsupported = errors.New("configured Kubernetes-backed discovery plugins are not supported: " +
	"setup runs only the discovery selected by --pool-name or --endpoint-selector")

// endpointDiscoveryConfigured reports whether the configuration references an
// endpoint discovery plugin.
func endpointDiscoveryConfigured(rawConfig *configapiv1.EndpointPickerConfig) bool {
	dl := rawConfig.DataLayer
	return dl != nil && dl.Discovery != nil && dl.Discovery.Endpoints != nil
}

// kubernetesDiscoveryPlugin reports whether the endpoint discovery plugin
// referenced by dataLayer.discovery.endpoints.pluginRef has a type registered
// with RegisterKubernetesDiscovery. It reads the raw config, so it can choose
// the run mode before any plugin is instantiated.
func kubernetesDiscoveryPlugin(rawConfig *configapiv1.EndpointPickerConfig) bool {
	if rawConfig == nil || !endpointDiscoveryConfigured(rawConfig) {
		return false
	}
	ref := rawConfig.DataLayer.Discovery.Endpoints.PluginRef
	for _, p := range rawConfig.Plugins {
		name := p.Name
		if name == "" {
			name = p.Type
		}
		if name == ref {
			return fwkplugin.IsKubernetesDiscovery(p.Type)
		}
	}
	return false
}

// validateKubernetesDiscoveryPluginFlags checks the flags when a configured
// Kubernetes-backed discovery plugin supplies the endpoints. No InferencePool
// is read, so the leader election lease, metrics and flow control scope use
// the name of the EPP Deployment instead of --pool-name, which is rejected
// together with the flags that select Pods or need file discovery.
func validateKubernetesDiscoveryPluginFlags(opts *runserver.Options) error {
	if opts.PoolName != "" {
		return errors.New("pool-name cannot be set when a discovery plugin supplies the endpoints: " +
			"no InferencePool is read, so the leader election lease, metrics and flow control scope " +
			"use the name of the EPP Deployment instead")
	}
	if opts.EndpointSelector != nil {
		return errors.New("endpoint-selector cannot be set when a discovery plugin supplies the endpoints")
	}
	if opts.ObjectivesFile != "" {
		return errors.New("objectives-file requires file discovery")
	}
	return nil
}

// flagDiscoverySource returns the discovery source selected by the flags
// without validating them: --endpoint-selector, when set, takes precedence
// over --pool-name. setup uses it because callers in tests set both.
func flagDiscoverySource(opts *runserver.Options) discoverySource {
	if opts.EndpointSelector != nil {
		return discoverySourceEndpointSelector
	}
	return discoverySourcePoolName
}
