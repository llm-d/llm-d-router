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

package datalayer

import (
	"context"

	"k8s.io/apimachinery/pkg/types"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

// PeerMetadata identifies a peer EPP replica participating in cross-replica
// state synchronization.
type PeerMetadata struct {
	// ID is the stable identity of the peer, unique across the peer set.
	ID types.NamespacedName
	// Address is the IP address of the peer replica. Consumers may identify the
	// peer's inbound connections by it, which fails when a proxy or NAT rewrites
	// the source address of the peer's traffic.
	Address string
	// Port is the port the peer listens on for state sync, as a string. Empty
	// when the discovery source does not expose a port.
	Port string
}

// PeerStore is the narrow interface required by NewPeerNotifier. Any store that
// implements PeerUpsert and PeerDelete satisfies it.
//
// PeerStore is intentionally separate from Datastore even if they have a similar
// shape: endpoints and peers have different consumers (scheduler vs. cross-replica syncer)
// and different lifecycles (bound to the InferencePool vs. the EPP deployment).
type PeerStore interface {
	PeerUpsert(ctx context.Context, meta *PeerMetadata)
	PeerDelete(id types.NamespacedName)
}

// PeerSource reads the live peer set. It is the consuming half of PeerStore:
// discovery writes through PeerUpsert and PeerDelete, a consumer reads through
// Peers. MemoryPeerStore implements both.
type PeerSource interface {
	// Peers returns a snapshot of the current peer set, ordered by ID. Each
	// call allocates a fresh snapshot, so a consumer should read it once per
	// sync cycle, not on every Get. See PeerDiscovery.Ready for how complete
	// the set is.
	Peers() []PeerMetadata
	// SelfID returns the ID under which peers discover this replica, or the
	// zero value when the peer discovery does not report it. Peers never
	// includes a non-zero SelfID.
	SelfID() types.NamespacedName
	// Ready returns the channel of PeerDiscovery.Ready, or nil when the source
	// has no peer discovery. An empty Peers means that this replica is alone
	// only once the channel is closed.
	Ready() <-chan struct{}
}

// SelfIdentifier is optionally implemented by a PeerDiscovery that knows the
// ID under which its peers discover this replica. Such a plugin never reports
// that ID as a peer. The runtime returns it from PeerSource.SelfID.
type SelfIdentifier interface {
	SelfID() types.NamespacedName
}

// PeerConsumer is an optional interface for a CrossReplicaSyncer that needs the
// discovered peer set, such as a peer-to-peer syncer with no external store. A
// syncer backed by its own store, such as Redis, does not implement it. A
// ScrapeSharer gets the peer set in the same way.
type PeerConsumer interface {
	// SetPeerSource supplies the source of the live peer set. The runtime calls
	// it once during startup, before serving begins, and only when peer
	// discovery is configured. See PeerDiscovery.Ready for how complete the set
	// is.
	SetPeerSource(source PeerSource)
}

// NewPeerNotifier wraps a PeerStore as a PeerNotifier.
func NewPeerNotifier(store PeerStore) PeerNotifier {
	return &peerNotifier{store: store}
}

type peerNotifier struct {
	store PeerStore
}

func (n *peerNotifier) Upsert(peer *PeerMetadata) {
	n.store.PeerUpsert(context.Background(), peer)
}

func (n *peerNotifier) Delete(id types.NamespacedName) {
	n.store.PeerDelete(id)
}

// PeerDiscovery discovers peer EPP replicas and drives their lifecycle through
// a PeerNotifier. Implementations are registered in the plugin registry and
// selected via EndpointPickerConfig.dataLayer.discovery.peers.pluginRef.
type PeerDiscovery interface {
	fwkplugin.Plugin

	// Start begins discovery and blocks until ctx is cancelled or a fatal
	// error occurs. The caller invokes Start in a dedicated goroutine.
	Start(ctx context.Context, notifier PeerNotifier) error

	// Ready returns a channel that is closed once discovery is delivering
	// peers. The peer set may be incomplete when Ready closes and changes over
	// time as replicas come and go, so consumers must tolerate a partial set.
	// A missing peer degrades sync accuracy; it does not block serving.
	Ready() <-chan struct{}
}

// PeerNotifier is the callback through which peer discovery communicates the set
// of live EPP replicas to consumers (e.g. a CrossReplicaSyncer). It mirrors
// DiscoveryNotifier: the k8s reconciler and any file-based discovery feed the
// same sink.
//
// PeerNotifier is NOT goroutine-safe. All calls must be made sequentially from a
// single goroutine so that an Upsert followed by a Delete for the same peer is
// applied in that order.
type PeerNotifier interface {
	// Upsert adds or updates a peer.
	Upsert(peer *PeerMetadata)
	// Delete removes a peer by its identity.
	Delete(id types.NamespacedName)
}
