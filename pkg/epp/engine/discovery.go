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

package engine

import (
	"errors"
	"fmt"
	"os"
	"regexp"

	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	"github.com/llm-d/llm-d-router/pkg/common"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	k8sdiscovery "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/k8s"
)

// Endpoint discovery is selected along two axes:
//
//   - DiscoverySource: where the endpoints come from: the Kubernetes Pod
//     discovery selected by --pool-name or --endpoint-selector, or the
//     EndpointDiscovery plugin referenced by
//     dataLayer.discovery.endpoints.pluginRef.
//   - RunMode: whether the EPP runs under a Kubernetes controller manager.
//     It follows from what the discovery plugin needs, not from where the
//     plugin is configured.

// DiscoverySource identifies where the endpoint set comes from.
type DiscoverySource int

const (
	// DiscoverySourceUnknown is the zero value. SelectDiscovery returns it
	// only together with an error.
	DiscoverySourceUnknown DiscoverySource = iota
	// DiscoverySourcePoolName discovers the Pods selected by the InferencePool
	// named by --pool-name.
	DiscoverySourcePoolName
	// DiscoverySourceEndpointSelector discovers the Pods matching
	// --endpoint-selector.
	DiscoverySourceEndpointSelector
	// DiscoverySourceConfig is the plugin referenced by
	// dataLayer.discovery.endpoints.pluginRef.
	DiscoverySourceConfig
)

// RunMode is how the EPP runs.
type RunMode int

const (
	// RunModeUnknown is the zero value. SelectDiscovery returns it only
	// together with an error.
	RunModeUnknown RunMode = iota
	// RunModeK8s runs under a Kubernetes controller manager, which provides
	// leader election, the authenticated metrics server, graceful drain, and
	// the watches of data layer notification sources.
	RunModeK8s
	// RunModeNonK8s runs without a controller manager or Kubernetes API
	// server. It serves discovery plugins that need no Kubernetes objects,
	// such as file-discovery.
	RunModeNonK8s
)

// SelectDiscovery returns the discovery source and run mode selected by cfg
// and rawConfig. A configured endpoint discovery plugin takes precedence and
// runs under the controller manager when its type is registered with
// RegisterKubernetesDiscovery; otherwise cfg must select exactly one of
// PoolName and EndpointSelector.
func SelectDiscovery(cfg *Config, rawConfig *configapiv1.EndpointPickerConfig) (DiscoverySource, RunMode, error) {
	if err := validateKubernetesDiscoveryPluginsSelected(rawConfig); err != nil {
		return DiscoverySourceUnknown, RunModeUnknown, err
	}
	if endpointDiscoveryConfigured(rawConfig) {
		if !KubernetesDiscoveryPlugin(rawConfig) {
			return DiscoverySourceConfig, RunModeNonK8s, nil
		}
		if err := validateKubernetesDiscoveryPluginFlags(cfg); err != nil {
			return DiscoverySourceUnknown, RunModeUnknown, err
		}
		return DiscoverySourceConfig, RunModeK8s, nil
	}
	if err := validateKubernetesDiscoveryFlags(cfg); err != nil {
		return DiscoverySourceUnknown, RunModeUnknown, err
	}
	return flagDiscoverySource(cfg), RunModeK8s, nil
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

// KubernetesDiscoveryPlugin reports whether the endpoint discovery plugin
// referenced by dataLayer.discovery.endpoints.pluginRef has a type registered
// with RegisterKubernetesDiscovery. It reads the raw config, so it can choose
// the run mode before any plugin is instantiated.
func KubernetesDiscoveryPlugin(rawConfig *configapiv1.EndpointPickerConfig) bool {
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

// validateKubernetesDiscoveryPluginFlags checks cfg when a configured
// Kubernetes-backed discovery plugin supplies the endpoints. No InferencePool
// is read: PoolName, when set, is only a logical name for the leader election
// lease, metrics and flow control scope (see PluginDiscoveryGKNN).
func validateKubernetesDiscoveryPluginFlags(cfg *Config) error {
	if cfg.EndpointSelector != nil {
		return errors.New("endpoint-selector cannot be set when a discovery plugin supplies the endpoints")
	}
	if cfg.ObjectivesFile != "" {
		return errObjectivesFileRequiresFileDiscovery
	}
	// Only the built-in Pod discovery reads this flag. A discovery plugin takes
	// its own setting, so a leftover flag would silently start every rank at 0.
	if cfg.DataParallelStartRankLabel != "" {
		return errors.New("data-parallel-start-rank-label applies only to Pod discovery; " +
			"set the discovery plugin's dataParallelStartRankLabel parameter instead")
	}
	return nil
}

// validateKubernetesDiscoveryFlags checks the fields the Kubernetes discovery
// path needs: an InferencePool name or an endpoint selector, but not both.
func validateKubernetesDiscoveryFlags(cfg *Config) error {
	if cfg.PoolName != "" && cfg.EndpointSelector != nil {
		return errors.New("pool-name and endpoint-selector cannot both be set")
	}
	if cfg.PoolName == "" && cfg.EndpointSelector == nil {
		return errors.New("either pool-name or endpoint-selector must be set")
	}
	if cfg.ObjectivesFile != "" {
		return errObjectivesFileRequiresFileDiscovery
	}
	return nil
}

// errObjectivesFileRequiresFileDiscovery is returned by both Kubernetes-mode
// validators: --objectives-file is read only in file-discovery mode.
var errObjectivesFileRequiresFileDiscovery = errors.New("objectives-file requires file discovery")

// flagDiscoverySource returns the discovery source selected by cfg without
// validating it: EndpointSelector, when set, takes precedence over PoolName.
func flagDiscoverySource(cfg *Config) DiscoverySource {
	if cfg.EndpointSelector != nil {
		return DiscoverySourceEndpointSelector
	}
	return DiscoverySourcePoolName
}

// KubernetesDiscovery is an endpoint discovery plugin that keeps the datastore
// populated from Kubernetes objects watched by the controller manager.
type KubernetesDiscovery interface {
	fwkdl.EndpointDiscovery
	// PoolGKNN identifies the pool the EPP serves.
	PoolGKNN() common.GKNN
	// Bind sets the datastore the plugin maintains and the reader it lists
	// Pods with, before the controller manager starts.
	Bind(store k8sdiscovery.Store, reader client.Reader)
}

// NewKubernetesDiscovery builds the discovery plugin for the discovery source
// selected by cfg: inference-pool-discovery for PoolName and
// static-selector-discovery for EndpointSelector.
func NewKubernetesDiscovery(cfg *Config) (KubernetesDiscovery, error) {
	gknn, err := extractGKNN(cfg.PoolName, cfg.PoolGroup, cfg.PoolNamespace, cfg.EndpointSelector)
	if err != nil {
		return nil, err
	}
	return NewKubernetesDiscoveryForGKNN(flagDiscoverySource(cfg), *gknn), nil
}

// NewKubernetesDiscoveryForGKNN builds the built-in Kubernetes discovery
// plugin for source and gknn without reading POD_NAME.
func NewKubernetesDiscoveryForGKNN(source DiscoverySource, gknn common.GKNN) KubernetesDiscovery {
	if source == DiscoverySourceEndpointSelector {
		return k8sdiscovery.NewStaticSelectorDiscovery(k8sdiscovery.StaticSelectorPluginType, gknn)
	}
	return k8sdiscovery.NewInferencePoolDiscovery(k8sdiscovery.InferencePoolPluginType, gknn)
}

// podNameAlphabet is the alphabet of the generated parts of a Deployment Pod
// name: the pod-template-hash of its ReplicaSet and the Pod's own suffix
// (k8s.io/apimachinery/pkg/util/rand). It has no vowels and no 0, 1 or 3.
const podNameAlphabet = "bcdfghjklmnpqrstvwxz2456789"

var (
	// deploymentPodNameRE matches <deployment>-<pod-template-hash>-<5 chars>.
	deploymentPodNameRE = regexp.MustCompile(`^(.+)-[` + podNameAlphabet + `]{1,10}-[` + podNameAlphabet + `]{5}$`)
	// statefulSetPodNameRE matches <statefulset>-<ordinal>.
	statefulSetPodNameRE = regexp.MustCompile(`^(.+)-(0|[1-9][0-9]*)$`)
)

// extractWorkloadName returns the name and kind of the Deployment or
// StatefulSet that owns the Pod named podName. A Deployment name is tried
// first: its generated suffixes use podNameAlphabet, which a StatefulSet
// ordinal such as "0" never matches.
func extractWorkloadName(podName string) (string, schema.GroupKind, error) {
	if m := deploymentPodNameRE.FindStringSubmatch(podName); m != nil {
		return m[1], schema.GroupKind{Group: "apps", Kind: "Deployment"}, nil
	}
	if m := statefulSetPodNameRE.FindStringSubmatch(podName); m != nil {
		return m[1], schema.GroupKind{Group: "apps", Kind: "StatefulSet"}, nil
	}
	return "", schema.GroupKind{}, fmt.Errorf("failed to parse a Deployment or StatefulSet name from pod name %s", podName)
}

func extractGKNN(poolName, poolGroup, poolNamespace string, endpointSelector labels.Selector) (*common.GKNN, error) {
	if poolName != "" {
		resolvedPoolNamespace := ResolvePoolNamespace(poolNamespace)
		poolNamespacedName := types.NamespacedName{
			Name:      poolName,
			Namespace: resolvedPoolNamespace,
		}
		poolGroupKind := schema.GroupKind{
			Group: poolGroup,
			Kind:  "InferencePool",
		}
		return &common.GKNN{
			NamespacedName: poolNamespacedName,
			GroupKind:      poolGroupKind,
		}, nil
	}

	if endpointSelector != nil {
		// --pool-name cannot be combined with --endpoint-selector, so POD_NAME
		// is the only way to name the EPP.
		gknn, err := eppWorkloadGKNN(poolNamespace)
		if err != nil {
			return nil, fmt.Errorf("%w; with --endpoint-selector the EPP is named after its Deployment or StatefulSet: "+
				"run it as one and set POD_NAME from metadata.name with the Downward API", err)
		}
		return gknn, nil
	}
	return nil, errors.New("can't construct gknn as both pool-name and endpoint-selector are missing")
}

// eppWorkloadGKNN identifies the EPP by its own Deployment or StatefulSet,
// whose name is derived from the POD_NAME environment variable. Discovery that
// serves no InferencePool uses it, so the leader election lease, metrics and
// flow control scope use the name of the EPP workload. Callers add the hint
// that fits their discovery mode to its errors.
func eppWorkloadGKNN(poolNamespace string) (*common.GKNN, error) {
	eppPodNameEnv := os.Getenv("POD_NAME")
	if eppPodNameEnv == "" {
		return nil, errors.New("failed to get environment variable POD_NAME")
	}
	eppName, kind, err := extractWorkloadName(eppPodNameEnv)
	if err != nil {
		return nil, err
	}
	return &common.GKNN{
		NamespacedName: types.NamespacedName{Namespace: ResolvePoolNamespace(poolNamespace), Name: eppName},
		GroupKind:      kind,
	}, nil
}

// PluginDiscoveryGKNN identifies the EPP when a configured discovery plugin
// supplies the endpoints. No InferencePool is read: poolName, when set, is a
// logical name, as in file-discovery mode, so that replicas of different
// workloads (such as a blue-green pair) share one name. Otherwise the name of
// the EPP's Deployment or StatefulSet is derived from POD_NAME.
func PluginDiscoveryGKNN(poolName, poolNamespace string) (*common.GKNN, error) {
	if poolName != "" {
		return &common.GKNN{
			NamespacedName: types.NamespacedName{Namespace: ResolvePoolNamespace(poolNamespace), Name: poolName},
		}, nil
	}
	gknn, err := eppWorkloadGKNN(poolNamespace)
	if err != nil {
		return nil, fmt.Errorf("%w; set --pool-name to name the EPP", err)
	}
	return gknn, nil
}

// ResolvePoolNamespace returns poolNamespace, or the NAMESPACE environment
// variable, or DefaultPoolNamespace when both are empty.
func ResolvePoolNamespace(poolNamespace string) string {
	if poolNamespace != "" {
		return poolNamespace
	}
	if nsEnv := os.Getenv("NAMESPACE"); nsEnv != "" {
		return nsEnv
	}
	return DefaultPoolNamespace
}

// ResolveEndpointDiscovery returns the discovery plugin identified by
// rawConfig.DataLayer.Discovery.Endpoints.PluginRef from handle.
func ResolveEndpointDiscovery(handle fwkplugin.Handle, rawConfig *configapiv1.EndpointPickerConfig) (fwkdl.EndpointDiscovery, error) {
	if !endpointDiscoveryConfigured(rawConfig) {
		return nil, errors.New("discovery: no endpoint discovery plugin configured")
	}
	ref := rawConfig.DataLayer.Discovery.Endpoints.PluginRef
	p := handle.Plugin(ref)
	if p == nil {
		return nil, fmt.Errorf("discovery: no plugin found with name %q", ref)
	}
	disc, ok := p.(fwkdl.EndpointDiscovery)
	if !ok {
		return nil, fmt.Errorf("discovery: plugin %q does not implement EndpointDiscovery", ref)
	}
	return disc, nil
}

// CheckKubernetesDiscoveryNotificationSource fails for a configured
// Kubernetes-backed discovery plugin that registers no notification source,
// which would otherwise never become ready. It runs after rt.Configure.
func CheckKubernetesDiscoveryNotificationSource(rt *datalayer.Runtime, disc fwkdl.EndpointDiscovery) error {
	if rt.HasNotificationExtractor(disc.TypedName()) {
		return nil
	}
	return fmt.Errorf("discovery plugin %s is registered as Kubernetes-backed but registers no notification source; "+
		"it must implement datalayer.Registrant and register a k8s-notification-source extractor", disc.TypedName())
}
