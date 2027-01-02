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
	"context"
	"fmt"
	"reflect"

	"github.com/go-logr/logr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/manager"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	"github.com/llm-d/llm-d-router/internal/runnable"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/dnspeer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/k8speer"
	"github.com/llm-d/llm-d-router/pkg/epp/statesync"
)

func samePlugin(a, b fwkplugin.Plugin) bool {
	if a == nil || b == nil {
		return false
	}
	va, vb := reflect.ValueOf(a), reflect.ValueOf(b)
	if va.Type() != vb.Type() || !va.Comparable() || !vb.Comparable() {
		return false
	}
	return a == b
}

func collectCrossReplicaSyncers(handle fwkplugin.Handle, extraSyncers ...fwkplugin.Plugin) []fwkplugin.Plugin {
	var syncers []fwkplugin.Plugin
	appendUnique := func(p fwkplugin.Plugin) {
		if p == nil {
			return
		}
		for _, existing := range syncers {
			if samePlugin(existing, p) {
				return
			}
		}
		syncers = append(syncers, p)
	}
	if handle != nil {
		appendUnique(handle.CrossReplicaSyncer())
	}
	for _, s := range extraSyncers {
		appendUnique(s)
	}
	return syncers
}

// ResolvePeerDiscovery returns the PeerDiscovery plugin referenced by
// rawConfig.DataLayer.Discovery.Peers, or nil when no peer discovery is
// configured. It fails when peers are not configured but any cross-replica
// syncer (data layer or extraSyncers such as flowControl.crossReplica)
// consumes them, or when the reference names no plugin, a plugin that is not a
// PeerDiscovery, a k8s-peer-discovery plugin outside poolNamespace, or a
// dns-peer-discovery plugin while a p2p-syncer uses TLS.
func ResolvePeerDiscovery(handle fwkplugin.Handle, rawConfig *configapiv1.EndpointPickerConfig, poolNamespace string, extraSyncers ...fwkplugin.Plugin) (fwkdl.PeerDiscovery, error) {
	var dl *configapiv1.DataLayerConfig
	if rawConfig != nil {
		dl = rawConfig.DataLayer
	}
	if dl == nil || dl.Discovery == nil || dl.Discovery.Peers == nil {
		for _, syncer := range collectCrossReplicaSyncers(handle, extraSyncers...) {
			if _, ok := syncer.(fwkdl.PeerConsumer); ok {
				return nil, fmt.Errorf("peerDiscovery: cross-replica syncer %q consumes the peer set, but dataLayer.discovery.peers is not configured",
					syncer.TypedName().Name)
			}
		}
		return nil, nil //nolint:nilnil // no peer discovery configured is not an error
	}

	ref := dl.Discovery.Peers.PluginRef
	var p fwkplugin.Plugin
	if handle != nil {
		p = handle.Plugin(ref)
	}
	if p == nil {
		return nil, fmt.Errorf("peerDiscovery: no plugin found with name %q", ref)
	}
	disc, ok := p.(fwkdl.PeerDiscovery)
	if !ok {
		return nil, fmt.Errorf("peerDiscovery: plugin %q does not implement PeerDiscovery", ref)
	}
	if k8sPeers, ok := p.(*k8speer.Plugin); ok && k8sPeers.Namespace() != poolNamespace {
		return nil, fmt.Errorf("peerDiscovery: plugin %q namespace %q must match pool namespace %q: the EPP Pod cache only covers the pool namespace, so peer Pods would never be seen",
			ref, k8sPeers.Namespace(), poolNamespace)
	}
	if _, ok := p.(*dnspeer.Plugin); ok {
		for _, syncer := range collectCrossReplicaSyncers(handle, extraSyncers...) {
			if ps, ok := syncer.(*p2p.P2PSyncer); ok && ps.TLSEnabled() {
				return nil, fmt.Errorf("peerDiscovery: plugin %q of type %s cannot be used with p2p-syncer TLS because it sets IP peer IDs without namespace/pod identity",
					ref, dnspeer.PluginType)
			}
		}
	}
	return disc, nil
}

// nonK8sPeerDiscovery returns the PeerDiscovery plugin to run in
// RunModeNonK8s, or nil when there is none. k8s-peer-discovery watches Pods
// through the manager, which this mode does not have, so it never runs here
// and a cross-replica syncer that consumes the peer set is rejected with it.
func nonK8sPeerDiscovery(handle fwkplugin.Handle, rawConfig *configapiv1.EndpointPickerConfig, extraSyncers ...fwkplugin.Plugin) (fwkdl.PeerDiscovery, error) {
	if _, ok := configuredPeerPlugin(handle, rawConfig).(*k8speer.Plugin); !ok {
		return ResolvePeerDiscovery(handle, rawConfig, "", extraSyncers...)
	}
	for _, syncer := range collectCrossReplicaSyncers(handle, extraSyncers...) {
		if _, ok := syncer.(fwkdl.PeerConsumer); ok {
			return nil, fmt.Errorf("peerDiscovery: cross-replica syncer %q consumes the peer set, but k8s-peer-discovery needs Kubernetes discovery",
				syncer.TypedName().Name)
		}
	}
	return nil, nil //nolint:nilnil // k8s-peer-discovery with no consumer is skipped, not an error
}

func configuredPeerPlugin(handle fwkplugin.Handle, rawConfig *configapiv1.EndpointPickerConfig) fwkplugin.Plugin {
	if handle == nil || rawConfig == nil || rawConfig.DataLayer == nil ||
		rawConfig.DataLayer.Discovery == nil || rawConfig.DataLayer.Discovery.Peers == nil {
		return nil
	}
	return handle.Plugin(rawConfig.DataLayer.Discovery.Peers.PluginRef)
}

// SetupPeerDiscovery runs the PeerDiscovery plugin referenced by
// rawConfig.DataLayer.Discovery.Peers, when set, as a manager runnable on
// every replica. Discovered peers land in a store handed to each configured
// cross-replica syncer (data layer and extraSyncers) that consumes them. A
// syncer that consumes them fails setup without peer discovery, since it would
// never exchange state.
func SetupPeerDiscovery(mgr ctrl.Manager, handle fwkplugin.Handle, rawConfig *configapiv1.EndpointPickerConfig, poolNamespace string, logger logr.Logger, extraSyncers ...fwkplugin.Plugin) error {
	disc, err := ResolvePeerDiscovery(handle, rawConfig, poolNamespace, extraSyncers...)
	if err != nil || disc == nil {
		return err
	}

	return mgr.Add(runnable.NoLeaderElection(manager.RunnableFunc(peerDiscoveryRunner(disc, handle, logger, extraSyncers...))))
}

// peerDiscoveryRunner connects a new peer store to the syncers that consume
// it and returns the function that runs disc until its context ends.
func peerDiscoveryRunner(disc fwkdl.PeerDiscovery, handle fwkplugin.Handle, logger logr.Logger, extraSyncers ...fwkplugin.Plugin) func(context.Context) error {
	peerStore := statesync.NewMemoryPeerStore()
	if self, ok := disc.(fwkdl.SelfIdentifier); ok {
		peerStore.SetSelfID(self.SelfID())
	}
	peerStore.SetReady(disc.Ready())
	connectPeerStore(handle, peerStore, logger, extraSyncers...)
	notifier := fwkdl.NewPeerNotifier(peerStore)
	return func(ctx context.Context) error {
		return disc.Start(ctx, notifier)
	}
}

// connectPeerStore hands the peer set to each configured cross-replica syncer
// that consumes peers, and to the extractors that share scrapes between
// replicas. A syncer backed by its own store does not implement
// PeerConsumer, so discovery runs and the set stays unread; the log line says
// so, because the peer set is then maintained for nothing.
func connectPeerStore(handle fwkplugin.Handle, source fwkdl.PeerSource, logger logr.Logger, extraSyncers ...fwkplugin.Plugin) {
	syncers := collectCrossReplicaSyncers(handle, extraSyncers...)
	connected := 0
	for _, syncer := range syncers {
		consumer, ok := syncer.(fwkdl.PeerConsumer)
		if !ok {
			continue
		}
		consumer.SetPeerSource(source)
		connected++
		logger.Info("Connected the peer set to the cross-replica syncer",
			"syncer", syncer.TypedName().String())
	}
	if handle != nil {
		for _, p := range handle.GetAllPlugins() {
			if sharer, ok := p.(fwkdl.ScrapeSharer); ok && sharer.SharesScrapes() {
				sharer.SetPeerSource(source)
				connected++
				logger.Info("Connected the peer set to the extractor", "extractor", p.TypedName().String())
			}
		}
	}
	if connected == 0 {
		logger.Info("Peer discovery is configured but no cross-replica syncer consumes the peer set",
			"syncerConfigured", len(syncers) > 0)
	}
}
