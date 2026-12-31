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

// Package statesync holds the cross-replica state synchronization membership.
package statesync

import (
	"cmp"
	"context"
	"slices"
	"sync"

	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// MemoryPeerStore is an in-memory PeerStore. Peer discovery writes the live peer
// set through PeerUpsert/PeerDelete; a CrossReplicaSyncer reads it via Peers.
type MemoryPeerStore struct {
	mu sync.RWMutex
	// peers is ordered by ID, with one entry per ID.
	peers []fwkdl.PeerMetadata
	self  types.NamespacedName
	ready <-chan struct{}
}

var (
	_ fwkdl.PeerStore  = (*MemoryPeerStore)(nil)
	_ fwkdl.PeerSource = (*MemoryPeerStore)(nil)
)

// NewMemoryPeerStore returns an empty MemoryPeerStore.
func NewMemoryPeerStore() *MemoryPeerStore {
	return &MemoryPeerStore{peers: []fwkdl.PeerMetadata{}}
}

// SetSelfID sets the ID that SelfID returns.
func (s *MemoryPeerStore) SetSelfID(id types.NamespacedName) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.self = id
}

// SelfID returns the ID set by SetSelfID, or the zero value.
func (s *MemoryPeerStore) SelfID() types.NamespacedName {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.self
}

// SetReady sets the channel that Ready returns.
func (s *MemoryPeerStore) SetReady(ready <-chan struct{}) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.ready = ready
}

// Ready returns the channel set by SetReady, or nil.
func (s *MemoryPeerStore) Ready() <-chan struct{} {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.ready
}

// PeerUpsert adds or replaces the peer identified by meta.ID.
func (s *MemoryPeerStore) PeerUpsert(_ context.Context, meta *fwkdl.PeerMetadata) {
	s.mu.Lock()
	defer s.mu.Unlock()
	i, found := s.search(meta.ID)
	if found {
		s.peers[i] = *meta
		return
	}
	s.peers = slices.Insert(s.peers, i, *meta)
}

// PeerDelete removes the peer with the given ID. Deleting an absent peer is a
// no-op.
func (s *MemoryPeerStore) PeerDelete(id types.NamespacedName) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if i, found := s.search(id); found {
		s.peers = slices.Delete(s.peers, i, i+1)
	}
}

// Peers returns a snapshot of the current peer set, ordered by ID for
// deterministic consumption.
func (s *MemoryPeerStore) Peers() []fwkdl.PeerMetadata {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return slices.Clone(s.peers)
}

// search returns the position of id in peers, or where to insert it. The caller
// holds mu.
func (s *MemoryPeerStore) search(id types.NamespacedName) (int, bool) {
	return slices.BinarySearchFunc(s.peers, id, func(p fwkdl.PeerMetadata, id types.NamespacedName) int {
		return cmp.Or(cmp.Compare(p.ID.Namespace, id.Namespace), cmp.Compare(p.ID.Name, id.Name))
	})
}
