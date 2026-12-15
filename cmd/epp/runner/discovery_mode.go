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
	"fmt"

	"sigs.k8s.io/controller-runtime/pkg/client"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	"github.com/llm-d/llm-d-router/pkg/common"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	k8sdiscovery "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/k8s"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

// Endpoint discovery is selected along two axes:
//
//   - discoverySource: where the endpoints come from: the Kubernetes Pod
//     discovery selected by --pool-name or --endpoint-selector, or the
//     EndpointDiscovery plugin referenced by
//     dataLayer.discovery.endpoints.pluginRef.
//   - runMode: whether the EPP runs under a Kubernetes controller manager.
//     It follows from what the discovery plugin needs, not from where the
//     plugin is configured.
//
// Run and validateConfig resolve both with selectDiscovery. setup, which runs
// only in Kubernetes mode, runs the configured Kubernetes-backed plugin when
// kubernetesDiscoveryPlugin reports one, and otherwise takes the source from
// the flags with flagDiscoverySource.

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
// precedence and runs under the controller manager when its type is
// registered with RegisterKubernetesDiscovery; otherwise the flags must select
// exactly one of --pool-name and --endpoint-selector. Run and validateConfig
// both call it, so they accept the same configurations.
func selectDiscovery(opts *runserver.Options, rawConfig *configapiv1.EndpointPickerConfig) (discoverySource, runMode, error) {
	if err := validateKubernetesDiscoveryPluginsSelected(rawConfig); err != nil {
		return discoverySourceUnknown, runModeUnknown, err
	}
	if endpointDiscoveryConfigured(rawConfig) {
		if !kubernetesDiscoveryPlugin(rawConfig) {
			return discoverySourceConfig, runModeNonK8s, nil
		}
		if err := validateKubernetesDiscoveryPluginFlags(opts); err != nil {
			return discoverySourceUnknown, runModeUnknown, err
		}
		return discoverySourceConfig, runModeK8s, nil
	}
	if err := validateKubernetesDiscoveryFlags(opts); err != nil {
		return discoverySourceUnknown, runModeUnknown, err
	}
	return flagDiscoverySource(opts), runModeK8s, nil
}

// validateKubernetesDiscoveryPluginsSelected rejects a configuration that
// lists a plugin registered with RegisterKubernetesDiscovery under plugins:
// without selecting it in dataLayer.discovery.endpoints.pluginRef. Every
// listed plugin registers its notification sources, but only the selected
// one is started, so the unselected plugin's source could never finish its
// initial sync and the EPP would never become ready.
func validateKubernetesDiscoveryPluginsSelected(rawConfig *configapiv1.EndpointPickerConfig) error {
	if rawConfig == nil {
		return nil
	}
	ref := ""
	if endpointDiscoveryConfigured(rawConfig) {
		ref = rawConfig.DataLayer.Discovery.Endpoints.PluginRef
	}
	for _, p := range rawConfig.Plugins {
		if !fwkplugin.IsKubernetesDiscovery(p.Type) {
			continue
		}
		name := p.Name
		if name == "" {
			name = p.Type
		}
		if name != ref {
			return fmt.Errorf("plugin %q of type %q is a Kubernetes discovery plugin but is not "+
				"dataLayer.discovery.endpoints.pluginRef: select it there or remove it", name, p.Type)
		}
	}
	return nil
}

// endpointDiscoveryConfigured reports whether the configuration references an
// endpoint discovery plugin. A nil configuration references none.
func endpointDiscoveryConfigured(rawConfig *configapiv1.EndpointPickerConfig) bool {
	if rawConfig == nil {
		return false
	}
	dl := rawConfig.DataLayer
	return dl != nil && dl.Discovery != nil && dl.Discovery.Endpoints != nil
}

// kubernetesDiscoveryPlugin reports whether the endpoint discovery plugin
// referenced by dataLayer.discovery.endpoints.pluginRef has a type registered
// with RegisterKubernetesDiscovery. It reads the raw config, so it can choose
// the run mode before any plugin is instantiated.
func kubernetesDiscoveryPlugin(rawConfig *configapiv1.EndpointPickerConfig) bool {
	if !endpointDiscoveryConfigured(rawConfig) {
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
// is read: --pool-name, when set, is only a logical name for the leader
// election lease, metrics and flow control scope (see pluginDiscoveryGKNN).
// The flags that select Pods or need file discovery are rejected.
func validateKubernetesDiscoveryPluginFlags(opts *runserver.Options) error {
	if opts.EndpointSelector != nil {
		return errors.New("endpoint-selector cannot be set when a discovery plugin supplies the endpoints")
	}
	if opts.ObjectivesFile != "" {
		return errObjectivesFileRequiresFileDiscovery
	}
	// Only the built-in Pod discovery reads this flag. A discovery plugin takes
	// its own setting, so a leftover flag would silently start every rank at 0.
	if opts.DataParallelStartRankLabel != "" {
		return errors.New("data-parallel-start-rank-label applies only to Pod discovery; " +
			"set the discovery plugin's dataParallelStartRankLabel parameter instead")
	}
	return nil
}

// errObjectivesFileRequiresFileDiscovery is returned by both Kubernetes-mode
// flag validators, validateKubernetesDiscoveryFlags and
// validateKubernetesDiscoveryPluginFlags: --objectives-file is read only in
// file-discovery mode.
var errObjectivesFileRequiresFileDiscovery = errors.New("objectives-file requires file discovery")

// flagDiscoverySource returns the discovery source selected by the flags
// without validating them: --endpoint-selector, when set, takes precedence
// over --pool-name. setup uses it because callers in tests set both.
func flagDiscoverySource(opts *runserver.Options) discoverySource {
	if opts.EndpointSelector != nil {
		return discoverySourceEndpointSelector
	}
	return discoverySourcePoolName
}

// kubernetesDiscovery is an endpoint discovery plugin that keeps the
// datastore populated from Kubernetes objects watched by the controller
// manager.
type kubernetesDiscovery interface {
	fwkdl.EndpointDiscovery
	// PoolGKNN identifies the pool the EPP serves.
	PoolGKNN() common.GKNN
	// Bind sets the datastore the plugin maintains and the reader it lists
	// Pods with, before the controller manager starts.
	Bind(store k8sdiscovery.Store, reader client.Reader)
}

// newKubernetesDiscovery builds the discovery plugin for the discovery source
// selected by the flags: inference-pool-discovery for --pool-name and
// static-selector-discovery for --endpoint-selector.
func newKubernetesDiscovery(opts *runserver.Options) (kubernetesDiscovery, error) {
	gknn, err := extractGKNN(opts.PoolName, opts.PoolGroup, opts.PoolNamespace, opts.EndpointSelector)
	if err != nil {
		return nil, err
	}
	return newKubernetesDiscoveryForGKNN(flagDiscoverySource(opts), *gknn), nil
}

// newKubernetesDiscoveryForGKNN builds the built-in Kubernetes discovery
// plugin for source and gknn without reading POD_NAME.
func newKubernetesDiscoveryForGKNN(source discoverySource, gknn common.GKNN) kubernetesDiscovery {
	if source == discoverySourceEndpointSelector {
		return k8sdiscovery.NewStaticSelectorDiscovery(k8sdiscovery.StaticSelectorPluginType, gknn)
	}
	return k8sdiscovery.NewInferencePoolDiscovery(k8sdiscovery.InferencePoolPluginType, gknn)
}
