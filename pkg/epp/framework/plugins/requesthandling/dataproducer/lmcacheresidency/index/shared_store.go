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
	"slices"
	"sort"
	"strings"
	"sync"
	"time"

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

// DefaultTierNames are the default tier names. The memory of an LMCache
// server has the name "node_cpu" and not "cpu": p2p-source-producer reads
// "cpu" as the CPU cache of the pod itself, which the pod can serve to a
// peer.
func DefaultTierNames() TierNames {
	return TierNames{L1: "node_cpu", L2: "storage", SharedL2: "shared_storage"}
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

// chunkKeyHash is the key of one page of a chunk in the shared index. The
// placements of a chunk are divided into pages, and each page is one index
// key (see sharedStore).
func chunkKeyHash(k Key, page int) kvblock.BlockHash {
	h := xxhash.New()
	_, _ = h.WriteString(chunkKeyNamespace)
	_, _ = h.WriteString(k.ModelName)
	_, _ = h.Write([]byte{0})
	_, _ = h.WriteString(k.CacheSalt)
	_, _ = h.Write([]byte{0})
	var n [24]byte
	binary.LittleEndian.PutUint64(n[:8], uint64(k.KVRank))        //#nosec G115 -- only the bit pattern is hashed
	binary.LittleEndian.PutUint64(n[8:16], uint64(k.ObjectGroup)) //#nosec G115 -- only the bit pattern is hashed
	binary.LittleEndian.PutUint64(n[16:], uint64(page))           //#nosec G115 -- only the bit pattern is hashed
	_, _ = h.Write(n[:])
	_, _ = h.Write(k.Hash[:])
	return kvblock.BlockHash(h.Sum64())
}

const (
	// DefaultEntriesPerKey is the default number of placements in one index
	// key. It is less than the default limit of entries for each key of the
	// in-memory index (podCacheSize, 10).
	DefaultEntriesPerKey = 8
	// defaultFullWriteInterval is the default time between two full writes
	// of the placements.
	defaultFullWriteInterval = time.Minute
)

// sharedStore keeps the placements in a kvblock.Index that other producers
// also use. It has its own lock. A placement is one PodEntry with a node or
// pool scope:
//
//	L1 on server S                  node:S     names.L1
//	L2, not shared, S, backend B    node:S#B   names.L2
//	L2, shared, backend B           pool:B     names.SharedL2
//
// An index can limit the number of entries of one key and remove the oldest
// entry above the limit. The store thus puts at most perKey placements of a
// chunk into one index key. The sorted placements of a chunk are divided
// into pages of perKey entries, and page n has the key chunkKeyHash(k, n). A
// page that is full tells a lookup to read the next page.
//
// The store keeps the entries that it wrote for each index key. A snapshot
// adds only the entries that are new and removes only the entries that are
// gone. An index can also remove a key when it is full, so the store writes
// all entries again at each fullEvery.
type sharedStore struct {
	kv    kvblock.Index
	names TierNames
	// ctx is the context of the calls that a snapshot makes. A lookup for a
	// request uses the context of the request.
	ctx       context.Context
	perKey    int
	fullEvery time.Duration
	now       func() time.Time

	mu sync.Mutex
	// known has the entries that the store wrote for each index key. Only
	// replaceAll changes it, and the calls of replaceAll are in sequence.
	known    map[kvblock.BlockHash][]kvblock.PodEntry
	chunks   int
	lastFull time.Time
}

func newSharedStore(kv kvblock.Index, names TierNames) *sharedStore {
	return &sharedStore{
		kv: kv, names: names.WithDefaults(), ctx: context.Background(),
		perKey: DefaultEntriesPerKey, fullEvery: defaultFullWriteInterval, now: time.Now,
		known: map[kvblock.BlockHash][]kvblock.PodEntry{},
	}
}

// len returns the number of chunk keys that have a placement.
func (s *sharedStore) len() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.chunks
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

func sameEntry(a, b kvblock.PodEntry) bool {
	return a.PodIdentifier == b.PodIdentifier && a.DeviceTier == b.DeviceTier
}

// minus returns the entries of a that are not in b. The two lists are short.
func minus(a, b []kvblock.PodEntry) []kvblock.PodEntry {
	var out []kvblock.PodEntry
	for _, x := range a {
		in := false
		for _, y := range b {
			if sameEntry(x, y) {
				in = true
				break
			}
		}
		if !in {
			out = append(out, x)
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

// change is a set of index keys that get the same entries in one call.
type change struct {
	entries []kvblock.PodEntry
	hashes  []kvblock.BlockHash
}

// changeSet groups the index keys by the entries of their change, so that
// the keys of one group go to the index in one call for each storeBatch keys.
type changeSet map[string]*change

func (c changeSet) add(h kvblock.BlockHash, es []kvblock.PodEntry) {
	var sig strings.Builder
	for _, e := range es {
		sig.WriteString(e.PodIdentifier)
		sig.WriteByte(0)
		sig.WriteString(e.DeviceTier)
		sig.WriteByte(0)
	}
	g, ok := c[sig.String()]
	if !ok {
		g = &change{entries: es}
		c[sig.String()] = g
	}
	g.hashes = append(g.hashes, h)
}

// apply makes one call for each storeBatch keys of each group. failed gets
// the keys and the entries of each call that returned an error.
func (c changeSet) apply(call func(hashes []kvblock.BlockHash, entries []kvblock.PodEntry) error, failed func(h kvblock.BlockHash, entries []kvblock.PodEntry)) {
	for _, g := range c {
		for rest := g.hashes; len(rest) > 0; {
			n := min(len(rest), storeBatch)
			if err := call(rest[:n], g.entries); err != nil {
				for _, h := range rest[:n] {
					failed(h, g.entries)
				}
			}
			rest = rest[n:]
		}
	}
}

// replaceAll makes the store equal to a directory snapshot. It adds the
// entries that the last snapshot did not have and removes the entries that
// this snapshot does not have. A key with no change gets no call of the
// index. At each fullEvery, it adds all entries again.
func (s *sharedStore) replaceAll(fresh map[Key][]Placement) {
	want := make(map[kvblock.BlockHash][]kvblock.PodEntry, len(fresh))
	chunks := 0
	for k, ps := range fresh {
		if len(ps) == 0 {
			continue
		}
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
		es = slices.CompactFunc(es, sameEntry)
		chunks++
		for page := 0; len(es) > 0; page++ {
			n := min(len(es), s.perKey)
			want[chunkKeyHash(k, page)] = es[:n:n]
			es = es[n:]
		}
	}

	now := s.now()
	s.mu.Lock()
	prev := s.known
	full := s.lastFull.IsZero() || now.Sub(s.lastFull) >= s.fullEvery
	s.mu.Unlock()

	adds, removes := changeSet{}, changeSet{}
	for h, es := range want {
		add := es
		if !full {
			add = minus(es, prev[h])
		}
		if len(add) > 0 {
			adds.add(h, add)
		}
	}
	for h, old := range prev {
		if gone := minus(old, want[h]); len(gone) > 0 {
			removes.add(h, gone)
		}
	}

	// The removals go first, so that a key does not get more than perKey
	// entries during the change. When a call fails, the record of its keys
	// keeps the difference, and the next snapshot makes the call again.
	failed := false
	removes.apply(
		func(hashes []kvblock.BlockHash, entries []kvblock.PodEntry) error {
			return s.kv.Evict(s.ctx, kvblock.RequestKey, hashes, entries)
		},
		func(h kvblock.BlockHash, entries []kvblock.PodEntry) {
			failed = true
			want[h] = append(slices.Clone(want[h]), entries...)
		})
	adds.apply(
		func(hashes []kvblock.BlockHash, entries []kvblock.PodEntry) error {
			return s.kv.Add(s.ctx, nil, hashes, entries)
		},
		func(h kvblock.BlockHash, entries []kvblock.PodEntry) {
			failed = true
			if rest := minus(want[h], entries); len(rest) > 0 {
				want[h] = rest
			} else {
				delete(want, h)
			}
		})

	s.mu.Lock()
	s.known = want
	s.chunks = chunks
	if full && !failed {
		s.lastFull = now
	}
	s.mu.Unlock()
}

// getAll returns the placements of each key, in the order of keys. A key
// with no entry has no placements, and the keys after it are read: the
// result is sparse. The index stops a lookup at the first key that has no
// entry, so getAll makes one call of the index for each storeBatch keys and
// one more call for each key with no entry. A key whose page is full has
// more calls, one for each more page.
func (s *sharedStore) getAll(ctx context.Context, keys []Key) ([][]Placement, error) {
	out := make([][]Placement, len(keys))
	if len(keys) == 0 {
		return out, nil
	}
	hashes := make([]kvblock.BlockHash, len(keys))
	for i, k := range keys {
		hashes[i] = chunkKeyHash(k, 0)
	}
	found, err := s.lookupAll(ctx, hashes)
	if err != nil {
		return nil, err
	}
	// take adds the placements of one page to key i. It returns true when
	// the page is full.
	take := func(i int, es []kvblock.PodEntry) bool {
		n := 0
		for _, e := range es {
			if p, ok := s.placementFrom(e); ok {
				out[i] = append(out[i], p)
				n++
			}
		}
		return n >= s.perKey
	}
	var more []int
	for i, h := range hashes {
		if take(i, found[h]) {
			more = append(more, i)
		}
	}
	for page := 1; len(more) > 0; page++ {
		next := make([]kvblock.BlockHash, len(more))
		for j, i := range more {
			next[j] = chunkKeyHash(keys[i], page)
		}
		found, err := s.lookupAll(ctx, next)
		if err != nil {
			return nil, err
		}
		rest := more[:0]
		for j, i := range more {
			if take(i, found[next[j]]) {
				rest = append(rest, i)
			}
		}
		more = rest
	}
	return out, nil
}
