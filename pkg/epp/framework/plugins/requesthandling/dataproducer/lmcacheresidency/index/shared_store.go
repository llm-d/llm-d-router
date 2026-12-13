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
	"sort"
	"strings"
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
	// ctx is the context of the calls that the feed makes. A lookup for a
	// request uses the context of the request.
	ctx context.Context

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

// storeBatch is the maximum number of keys in one call of the index.
const storeBatch = 1024

// noPodFilter is the pod filter of a lookup that returns all entries.
var noPodFilter = sets.New[string]()

func hashesOf(keys []Key) []kvblock.BlockHash {
	out := make([]kvblock.BlockHash, len(keys))
	for i, k := range keys {
		out[i] = chunkKeyHash(k)
	}
	return out
}

// own returns the entries that this store wrote.
func (s *sharedStore) own(all []kvblock.PodEntry) []kvblock.PodEntry {
	out := all[:0:0]
	for _, e := range all {
		if _, ok := s.placementFrom(e); ok {
			out = append(out, e)
		}
	}
	return out
}

// lookupAll returns the entries of every key, with one call of the index for
// each storeBatch keys and one more call for each key that has no entry. A
// lookup of the index stops at the first key with no entry: lookupAll
// continues after that key.
func (s *sharedStore) lookupAll(ctx context.Context, hashes []kvblock.BlockHash) (map[kvblock.BlockHash][]kvblock.PodEntry, error) {
	out := make(map[kvblock.BlockHash][]kvblock.PodEntry, len(hashes))
	for rest := hashes; len(rest) > 0; {
		n := min(len(rest), storeBatch)
		found, err := s.kv.Lookup(ctx, rest[:n], noPodFilter)
		if err != nil {
			return nil, err
		}
		next := n
		for i, h := range rest[:n] {
			es, ok := found[h]
			if !ok {
				next = i + 1
				break
			}
			out[h] = es
		}
		rest = rest[next:]
	}
	return out, nil
}

// forget removes from the key set each key that has no entry of this store.
func (s *sharedStore) forget(hashes []kvblock.BlockHash) {
	found, err := s.lookupAll(s.ctx, hashes)
	if err != nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, h := range hashes {
		if len(s.own(found[h])) == 0 {
			delete(s.known, h)
		}
	}
}

// storeMany adds one placement to each key, with one call of the index for
// each storeBatch keys.
func (s *sharedStore) storeMany(keys []Key, p Placement) {
	entry := []kvblock.PodEntry{s.entryFor(p.Server, p.Tier, p.Backend, p.Shared)}
	hashes := hashesOf(keys)
	for rest := hashes; len(rest) > 0; {
		n := min(len(rest), storeBatch)
		if err := s.kv.Add(s.ctx, nil, rest[:n], entry); err == nil {
			s.mu.Lock()
			for _, h := range rest[:n] {
				s.known[h] = struct{}{}
			}
			s.mu.Unlock()
		}
		rest = rest[n:]
	}
}

// removeMany deletes the placement of one server on one tier and backend
// from each key, with one call of the index for each storeBatch keys.
func (s *sharedStore) removeMany(keys []Key, server string, tier coord.Tier, backend string) {
	if len(keys) == 0 {
		return
	}
	// A delete event does not say if the backend is shared. Remove the
	// entry of the server and the entry of the pool for this backend.
	victims := []kvblock.PodEntry{s.entryFor(server, tier, backend, false)}
	if tier != coord.TierL1 {
		victims = append(victims, s.entryFor(server, tier, backend, true))
	}
	hashes := hashesOf(keys)
	for rest := hashes; len(rest) > 0; {
		n := min(len(rest), storeBatch)
		_ = s.kv.Evict(s.ctx, kvblock.RequestKey, rest[:n], victims)
		rest = rest[n:]
	}
	s.forget(hashes)
}

// dropTier removes every L1 placement of one server. The L2 placements stay.
// The key set keeps the keys: the next snapshot corrects it.
func (s *sharedStore) dropTier(server string, tier coord.Tier) {
	if tier != coord.TierL1 {
		return
	}
	_ = s.kv.Clear(s.ctx, kvblock.ScopedIdentifier(kvblock.ScopeNode, server, ""))
}

// replaceAll makes the store equal to a directory snapshot. The keys that
// have the same placements go to the index in one call for each storeBatch
// keys.
func (s *sharedStore) replaceAll(fresh map[Key][]Placement) {
	type group struct {
		entries []kvblock.PodEntry
		hashes  []kvblock.BlockHash
	}
	want := make(map[kvblock.BlockHash][]kvblock.PodEntry, len(fresh))
	groups := map[string]*group{}
	for k, ps := range fresh {
		if len(ps) == 0 {
			continue
		}
		h := chunkKeyHash(k)
		es := make([]kvblock.PodEntry, 0, len(ps))
		for _, p := range ps {
			es = append(es, s.entryFor(p.Server, p.Tier, p.Backend, p.Shared))
		}
		sort.Slice(es, func(i, j int) bool {
			if es[i].PodIdentifier != es[j].PodIdentifier {
				return es[i].PodIdentifier < es[j].PodIdentifier
			}
			return es[i].DeviceTier < es[j].DeviceTier
		})
		want[h] = es
		var sig strings.Builder
		for _, e := range es {
			sig.WriteString(e.PodIdentifier)
			sig.WriteByte(0)
			sig.WriteString(e.DeviceTier)
			sig.WriteByte(0)
		}
		g, ok := groups[sig.String()]
		if !ok {
			g = &group{entries: es}
			groups[sig.String()] = g
		}
		g.hashes = append(g.hashes, h)
	}
	for _, g := range groups {
		for rest := g.hashes; len(rest) > 0; {
			n := min(len(rest), storeBatch)
			_ = s.kv.Add(s.ctx, nil, rest[:n], g.entries)
			rest = rest[n:]
		}
	}
	s.mu.Lock()
	old := make([]kvblock.BlockHash, 0, len(s.known))
	for h := range s.known {
		old = append(old, h)
	}
	s.known = make(map[kvblock.BlockHash]struct{}, len(want))
	for h := range want {
		s.known[h] = struct{}{}
	}
	s.mu.Unlock()
	// Remove the entries of this store that the snapshot does not have.
	found, err := s.lookupAll(s.ctx, old)
	if err != nil {
		return
	}
	for _, h := range old {
		var stale []kvblock.PodEntry
		for _, e := range s.own(found[h]) {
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

// getPrefix returns the placements of each key, in the order of keys, with
// one call of the index. The index stops at the first key that has no entry:
// that key and each key after it have no placements in the result. This is
// correct for a prefix lookup, which also stops there.
func (s *sharedStore) getPrefix(ctx context.Context, keys []Key) ([][]Placement, error) {
	out := make([][]Placement, len(keys))
	if len(keys) == 0 {
		return out, nil
	}
	hashes := hashesOf(keys)
	found, err := s.kv.Lookup(ctx, hashes, noPodFilter)
	if err != nil {
		return nil, err
	}
	for i, h := range hashes {
		es := found[h]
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
	return out, nil
}
