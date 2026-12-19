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

	"github.com/go-logr/logr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/manager"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	"github.com/llm-d/llm-d-router/internal/runnable"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/k8speer"
	"github.com/llm-d/llm-d-router/pkg/epp/statesync"
)

// ResolvePeerDiscovery returns the PeerDiscovery plugin referenced by
// rawConfig.DataLayer.Discovery.Peers, or nil when no peer discovery is
// configured. It fails when peers are not configured but the cross-replica
// syncer consumes them, or when the reference names no plugin, a plugin that
// is not a PeerDiscovery, or a k8s-peer-discovery plugin outside poolNamespace.
func ResolvePeerDiscovery(handle fwkplugin.Handle, rawConfig *configapiv1.EndpointPickerConfig, poolNamespace string) (fwkdl.PeerDiscovery, error) {
	var dl *configapiv1.DataLayerConfig
	if rawConfig != nil {
		dl = rawConfig.DataLayer
	}
	if dl == nil || dl.Discovery == nil || dl.Discovery.Peers == nil {
		if handle != nil {
			syncer := handle.CrossReplicaSyncer()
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
	return disc, nil
}

// SetupPeerDiscovery runs the PeerDiscovery plugin referenced by
// rawConfig.DataLayer.Discovery.Peers, when set, as a manager runnable on
// every replica. Discovered peers land in a store handed to the configured
// cross-replica syncer when it consumes them. A syncer that consumes them
// fails setup without peer discovery, since it would never exchange state.
func SetupPeerDiscovery(mgr ctrl.Manager, handle fwkplugin.Handle, rawConfig *configapiv1.EndpointPickerConfig, poolNamespace string, logger logr.Logger) error {
	disc, err := ResolvePeerDiscovery(handle, rawConfig, poolNamespace)
	if err != nil || disc == nil {
		return err
	}

	peerStore := statesync.NewMemoryPeerStore()
	connectPeerStore(handle, peerStore, logger)
	notifier := fwkdl.NewPeerNotifier(peerStore)
	return mgr.Add(runnable.NoLeaderElection(manager.RunnableFunc(func(ctx context.Context) error {
		return disc.Start(ctx, notifier)
	})))
}

// connectPeerStore hands the peer set to the configured cross-replica syncer
// when it consumes peers. A syncer backed by its own store does not implement
// PeerConsumer, so discovery runs and the set stays unread; the log line says
// so, because the peer set is then maintained for nothing.
func connectPeerStore(handle fwkplugin.Handle, source fwkdl.PeerSource, logger logr.Logger) {
	var syncer fwkplugin.Plugin
	if handle != nil {
		syncer = handle.CrossReplicaSyncer()
	}
	consumer, ok := syncer.(fwkdl.PeerConsumer)
	if !ok {
		logger.Info("Peer discovery is configured but no cross-replica syncer consumes the peer set",
			"syncerConfigured", syncer != nil)
		return
	}
	consumer.SetPeerSource(source)
	logger.Info("Connected the peer set to the cross-replica syncer",
		"syncer", syncer.TypedName().String())
}
