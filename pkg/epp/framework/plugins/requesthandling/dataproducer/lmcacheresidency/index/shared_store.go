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

package index

import (
	"context"
	"encoding/binary"
	"sync"

	"github.com/cespare/xxhash/v2"
	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/coord"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// TierNames are the device tier names that the LMCache tiers get in the
// index and in PrefixCacheMatchInfo.CachedBlocksByTier.
type TierNames struct {
	// L1 is the CPU memory of the LMCache server of a node.
	L1 string `json:"l1"`
	// L2 is an L2 backend that only its server can read.
	L2 string `json:"l2"`
	// SharedL2 is an L2 backend that all servers of the pool can read.
	SharedL2 string `json:"sharedL2"`
}

// DefaultTierNames are tier names that the kvcache package already knows.
func DefaultTierNames() TierNames {
	return TierNames{L1: "cpu", L2: "storage", SharedL2: "shared_storage"}
}

// WithDefaults fills the empty names.
func (n TierNames) WithDefaults() TierNames {
	d := DefaultTierNames()
	if n.L1 == "" {
		n.L1 = d.L1
	}
	if n.L2 == "" {
		n.L2 = d.L2
	}
	if n.SharedL2 == "" {
		n.SharedL2 = d.SharedL2
	}
	return n
}

// chunkKeyNamespace keeps the chunk keys apart from the block keys of the
// router in the same index.
const chunkKeyNamespace = "lmcache-chunk\x00"

// chunkKeyHash is the key of a chunk in the shared index.
func chunkKeyHash(k Key) kvblock.BlockHash {
	h := xxhash.New()
	_, _ = h.WriteString(chunkKeyNamespace)
	_, _ = h.WriteString(k.ModelName)
	_, _ = h.Write([]byte{0})
	_, _ = h.WriteString(k.CacheSalt)
	_, _ = h.Write([]byte{0})
	var n [16]byte
	binary.LittleEndian.PutUint64(n[:8], uint64(k.KVRank))      //#nosec G115 -- only the bit pattern is hashed
	binary.LittleEndian.PutUint64(n[8:], uint64(k.ObjectGroup)) //#nosec G115 -- only the bit pattern is hashed
	_, _ = h.Write(n[:])
	_, _ = h.Write(k.Hash[:])
	return kvblock.BlockHash(h.Sum64())
}

// sharedStore keeps the placements in a kvblock.Index that other producers
// also use. It has its own lock. A placement is one PodEntry with a node or
// pool scope:
//
//	L1 on server S                  node:S     names.L1
//	L2, not shared, S, backend B    node:S#B   names.L2
//	L2, shared, backend B           pool:B     names.SharedL2
//
// The store keeps only the set of its key hashes, for the key count and for
// the difference with a snapshot. It does not keep incarnations.
type sharedStore struct {
	kv    kvblock.Index
	names TierNames
	ctx   context.Context

	mu    sync.Mutex
	known map[kvblock.BlockHash]struct{}
}

func newSharedStore(kv kvblock.Index, names TierNames) *sharedStore {
	return &sharedStore{kv: kv, names: names.WithDefaults(), ctx: context.Background(), known: map[kvblock.BlockHash]struct{}{}}
}

func (s *sharedStore) len() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.known)
}

func (s *sharedStore) entryFor(server string, tier coord.Tier, backend string, shared bool) kvblock.PodEntry {
	switch {
	case tier == coord.TierL1:
		return kvblock.PodEntry{PodIdentifier: kvblock.ScopedIdentifier(kvblock.ScopeNode, server, ""), DeviceTier: s.names.L1}
	case shared:
		return kvblock.PodEntry{PodIdentifier: kvblock.ScopedIdentifier(kvblock.ScopePool, "", backend), DeviceTier: s.names.SharedL2}
	default:
		return kvblock.PodEntry{PodIdentifier: kvblock.ScopedIdentifier(kvblock.ScopeNode, server, backend), DeviceTier: s.names.L2}
	}
}

// placementFrom converts an index entry back. ok is false for an entry that
// this store did not write.
func (s *sharedStore) placementFrom(e kvblock.PodEntry) (Placement, bool) {
	scope, owner, backend := kvblock.ParseScopedIdentifier(e.PodIdentifier)
	switch {
	case scope == kvblock.ScopeNode && e.DeviceTier == s.names.L1 && backend == "":
		return Placement{Server: owner, Tier: coord.TierL1}, true
	case scope == kvblock.ScopeNode && e.DeviceTier == s.names.L2:
		return Placement{Server: owner, Tier: coord.TierL2, Backend: backend}, true
	case scope == kvblock.ScopePool && e.DeviceTier == s.names.SharedL2:
		return Placement{Tier: coord.TierL2, Backend: backend, Shared: true}, true
	}
	return Placement{}, false
}

// entries returns the entries of one key that this store wrote.
func (s *sharedStore) entries(h kvblock.BlockHash) []kvblock.PodEntry {
	found, err := s.kv.Lookup(s.ctx, []kvblock.BlockHash{h}, sets.New[string]())
	if err != nil {
		return nil
	}
	all := found[h]
	out := all[:0:0]
	for _, e := range all {
		if _, ok := s.placementFrom(e); ok {
			out = append(out, e)
		}
	}
	return out
}

// store adds a placement.
func (s *sharedStore) store(k Key, p Placement) {
	h := chunkKeyHash(k)
	if err := s.kv.Add(s.ctx, nil, []kvblock.BlockHash{h}, []kvblock.PodEntry{s.entryFor(p.Server, p.Tier, p.Backend, p.Shared)}); err != nil {
		return
	}
	s.mu.Lock()
	s.known[h] = struct{}{}
	s.mu.Unlock()
}

// remove deletes the placement of one server on one tier and backend. It
// returns false when the store has no such placement.
func (s *sharedStore) remove(k Key, server string, tier coord.Tier, backend string) bool {
	h := chunkKeyHash(k)
	// A delete event does not say if the backend is shared. Remove the
	// entry of the server and the entry of the pool for this backend.
	victims := []kvblock.PodEntry{s.entryFor(server, tier, backend, false)}
	if tier != coord.TierL1 {
		victims = append(victims, s.entryFor(server, tier, backend, true))
	}
	before := s.entries(h)
	removed := false
	for _, v := range victims {
		for _, e := range before {
			if e.PodIdentifier == v.PodIdentifier && e.DeviceTier == v.DeviceTier {
				removed = true
			}
		}
	}
	if !removed {
		return false
	}
	_ = s.kv.Evict(s.ctx, kvblock.RequestKey, []kvblock.BlockHash{h}, victims)
	if len(s.entries(h)) == 0 {
		s.mu.Lock()
		delete(s.known, h)
		s.mu.Unlock()
	}
	return true
}

// dropTier removes every L1 placement of one server. The L2 placements stay.
func (s *sharedStore) dropTier(server string, tier coord.Tier) {
	if tier != coord.TierL1 {
		return
	}
	_ = s.kv.Clear(s.ctx, kvblock.ScopedIdentifier(kvblock.ScopeNode, server, ""))
}

// replaceAll makes the store equal to a directory snapshot.
func (s *sharedStore) replaceAll(fresh map[Key][]Placement) {
	want := make(map[kvblock.BlockHash][]kvblock.PodEntry, len(fresh))
	for k, ps := range fresh {
		h := chunkKeyHash(k)
		for _, p := range ps {
			want[h] = append(want[h], s.entryFor(p.Server, p.Tier, p.Backend, p.Shared))
		}
	}
	for h, es := range want {
		_ = s.kv.Add(s.ctx, nil, []kvblock.BlockHash{h}, es)
	}
	s.mu.Lock()
	old := s.known
	s.known = make(map[kvblock.BlockHash]struct{}, len(want))
	for h := range want {
		s.known[h] = struct{}{}
	}
	s.mu.Unlock()
	for h := range old {
		var stale []kvblock.PodEntry
		for _, e := range s.entries(h) {
			keep := false
			for _, w := range want[h] {
				if w.PodIdentifier == e.PodIdentifier && w.DeviceTier == e.DeviceTier {
					keep = true
					break
				}
			}
			if !keep {
				stale = append(stale, e)
			}
		}
		if len(stale) > 0 {
			_ = s.kv.Evict(s.ctx, kvblock.RequestKey, []kvblock.BlockHash{h}, stale)
		}
	}
}

// getMany returns the placements of each key, in the order of keys.
func (s *sharedStore) getMany(keys []Key) [][]Placement {
	out := make([][]Placement, len(keys))
	for i, k := range keys {
		es := s.entries(chunkKeyHash(k))
		if len(es) == 0 {
			continue
		}
		ps := make([]Placement, 0, len(es))
		for _, e := range es {
			if p, ok := s.placementFrom(e); ok {
				ps = append(ps, p)
			}
		}
		out[i] = ps
	}
	return out
}
