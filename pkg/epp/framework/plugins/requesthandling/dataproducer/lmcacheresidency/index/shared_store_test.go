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
	"errors"
	"fmt"
	"slices"
	"testing"
	"time"

	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/coord"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

func newKV(t *testing.T) kvblock.Index {
	t.Helper()
	kv, err := kvblock.NewInMemoryIndex(nil)
	if err != nil {
		t.Fatal(err)
	}
	return kv
}

func TestSharedStore(t *testing.T) {
	kv := newKV(t)
	s := newSharedStore(kv, TierNames{})
	s.replaceAll(map[Key][]Placement{
		key(1): {{Server: "ns:e:a", Tier: coord.TierL1}, {Server: "ns:e:a", Tier: coord.TierL2, Backend: "fs_native", Shared: true}},
		key(2): {{Server: "ns:e:a", Tier: coord.TierL1}, {Server: "ns:e:b", Tier: coord.TierL1}},
		key(3): {{Server: "ns:e:b", Tier: coord.TierL2, Backend: "disk"}},
		key(5): {},
	})
	if s.len() != 3 {
		t.Fatalf("len = %d, want 3", s.len())
	}
	got := s.getMany([]Key{key(1), key(9), key(3)})
	if len(got[0]) != 2 || got[1] != nil || len(got[2]) != 1 {
		t.Fatalf("getMany = %+v", got)
	}
	var l1, l2 *Placement
	for i := range got[0] {
		if got[0][i].Tier == coord.TierL1 {
			l1 = &got[0][i]
		} else {
			l2 = &got[0][i]
		}
	}
	if l1 == nil || l1.Server != "ns:e:a" || l1.Shared {
		t.Errorf("L1 placement = %+v", l1)
	}
	if l2 == nil || !l2.Shared || l2.Backend != "fs_native" {
		t.Errorf("shared L2 placement = %+v", l2)
	}
	if p := got[2][0]; p.Server != "ns:e:b" || p.Backend != "disk" || p.Shared || p.Tier != coord.TierL2 {
		t.Errorf("own L2 placement = %+v", p)
	}

	// the index holds the entries with a scope
	found, err := kv.Lookup(context.Background(), []kvblock.BlockHash{chunkKeyHash(key(1), 0)}, sets.New[string]())
	if err != nil {
		t.Fatal(err)
	}
	ids := map[string]string{}
	for _, e := range found[chunkKeyHash(key(1), 0)] {
		ids[e.PodIdentifier] = e.DeviceTier
	}
	if ids["node:ns:e:a"] != "node_cpu" || ids["pool:fs_native"] != "shared_storage" {
		t.Errorf("index entries = %v", ids)
	}

	// the next snapshot: key 1 loses its L1 placement, key 2 goes, key 3
	// changes tier, key 4 is new
	s.replaceAll(map[Key][]Placement{
		key(1): {{Server: "ns:e:a", Tier: coord.TierL2, Backend: "fs_native", Shared: true}},
		key(3): {{Server: "ns:e:b", Tier: coord.TierL1}},
		key(4): {{Server: "ns:e:a", Tier: coord.TierL1}},
	})
	got = s.getMany([]Key{key(1), key(2), key(3), key(4)})
	if len(got[0]) != 1 || !got[0][0].Shared {
		t.Errorf("key 1 after the snapshot: %+v", got[0])
	}
	if got[1] != nil {
		t.Errorf("key 2 is not in the snapshot but stays: %+v", got[1])
	}
	if len(got[2]) != 1 || got[2][0].Tier != coord.TierL1 {
		t.Errorf("key 3 after the snapshot: %+v", got[2])
	}
	if len(got[3]) != 1 {
		t.Errorf("key 4 after the snapshot: %+v", got[3])
	}
	if s.len() != 3 {
		t.Errorf("len = %d after the snapshot, want 3", s.len())
	}
}

func TestSharedStoreNoCollisionWithBlockKeys(t *testing.T) {
	kv := newKV(t)
	ctx := context.Background()
	pod := kvblock.PodEntry{PodIdentifier: "10.0.0.5:8000", DeviceTier: "gpu"}
	if err := kv.Add(ctx, []kvblock.BlockHash{11}, []kvblock.BlockHash{22}, []kvblock.PodEntry{pod}); err != nil {
		t.Fatal(err)
	}
	s := newSharedStore(kv, TierNames{})
	s.replaceAll(map[Key][]Placement{key(1): {{Server: "ns:e:a", Tier: coord.TierL1}}})
	found, err := kv.Lookup(ctx, []kvblock.BlockHash{22}, sets.New("10.0.0.5:8000"))
	if err != nil {
		t.Fatal(err)
	}
	if len(found[22]) != 1 || found[22][0].PodIdentifier != "10.0.0.5:8000" {
		t.Errorf("block key lookup = %+v", found)
	}
	// a pod filter does not return the scoped entry of a chunk key
	found, err = kv.Lookup(ctx, []kvblock.BlockHash{chunkKeyHash(key(1), 0)}, sets.New("10.0.0.5:8000"))
	if err != nil {
		t.Fatal(err)
	}
	if len(found) != 0 {
		t.Errorf("chunk key with a pod filter = %+v, want nothing", found)
	}
	// a clear of the pod does not remove the chunk
	if err := kv.Clear(ctx, "10.0.0.5:8000"); err != nil {
		t.Fatal(err)
	}
	if got := s.getMany([]Key{key(1)})[0]; len(got) != 1 {
		t.Errorf("chunk after a clear of the pod: %+v", got)
	}
}

func TestLookupPlacements(t *testing.T) {
	ix, _ := newTestIndex(t)
	a, b := "ns:e:a", "ns:e:b"
	shared := onL2(a, "fs_native", true)
	ix.ApplySnapshot([]coord.KeyPlacements{
		// prompt 1: chunks 1,2,3 in L1 of a and in the shared L2
		held(1, onL1(a), shared), held(2, onL1(a), shared), held(3, onL1(a), shared),
		// prompt 2: chunks 11,12 only in L1 of a; chunks 13,14 only in the shared L2
		held(11, onL1(a)), held(12, onL1(a)), held(13, shared), held(14, shared),
		// prompt 3: chunk 21 in no location; chunk 22 in L1 of a; chunk 23
		// in no location; chunk 24 in the shared L2
		held(22, onL1(a)), held(24, shared),
		held(99, onL1(b)),
	})
	l1a, pool := l1Location(a), sharedLocation("fs_native")

	q := Query{Keys: [][]Key{{key(1)}, {key(2)}, {key(3)}, {key(4)}}, Servers: []string{a, b}, L2Order: []string{"fs_native"}}
	got := ix.read(t, q)
	if got.runs(l1a) != "0-3" || got.runs(pool) != "0-3" {
		t.Errorf("prompt 1: runs = %+v", got.Runs)
	}
	if o := got.Servers[a].Order; !slices.Equal(o, []string{l1a, pool}) {
		t.Errorf("prompt 1, server a reads %v, want its L1 and then the shared L2", o)
	}
	if o := got.Servers[b].Order; !slices.Equal(o, []string{pool}) {
		t.Errorf("prompt 1, server b reads %v, want only the shared L2", o)
	}
	if l := got.Locations[l1a]; l.Tier != "node_cpu" || l.Generation != "1" {
		t.Errorf("L1 location = %+v, want tier node_cpu and the incarnation 1 as generation", l)
	}
	if l := got.Locations[pool]; l.Tier != "shared_storage" || l.Generation != "" {
		t.Errorf("shared location = %+v, want tier shared_storage and no generation", l)
	}

	// the prefix changes location in the middle
	q.Keys = [][]Key{{key(11)}, {key(12)}, {key(13)}, {key(14)}}
	got = ix.read(t, q)
	if got.runs(l1a) != "0-2" || got.runs(pool) != "2-4" {
		t.Errorf("prompt 2: runs = %+v", got.Runs)
	}

	// a chunk is in the result when the chunk before it is in no location
	q.Keys = [][]Key{{key(21)}, {key(22)}, {key(23)}, {key(24)}}
	got = ix.read(t, q)
	if got.runs(l1a) != "1-2" || got.runs(pool) != "3-4" {
		t.Errorf("prompt 3: runs = %+v, want chunk 1 in L1 of a and chunk 3 in the shared L2", got.Runs)
	}

	// an L2 backend that is not in the order does not count
	q.Keys = [][]Key{{key(1)}}
	q.L2Order = []string{"other"}
	if got := ix.read(t, q); got.runs(pool) != "" || len(got.Servers[b].Order) != 0 {
		t.Errorf("backend not in L2Order: %+v", got)
	}

	// the usage data of the coordinator limits the readers of a shared backend
	q.L2Order = nil
	ix.SetUsage([]coord.InstanceUsage{
		{InstanceID: a, Modules: []coord.UsageModule{{Tier: coord.TierL1}, {Tier: coord.TierL2, Backend: "fs_native", Shared: true}}},
		{InstanceID: b, Modules: []coord.UsageModule{{Tier: coord.TierL1}}},
	})
	got = ix.read(t, q)
	if !slices.Equal(got.Servers[a].Order, []string{l1a, pool}) || len(got.Servers[b].Order) != 0 {
		t.Errorf("with usage data: a reads %v, b reads %v, want the shared L2 only for a", got.Servers[a].Order, got.Servers[b].Order)
	}
	ix.SetUsage(nil)

	// a new incarnation of the server is a new generation of its locations
	next := onL1(a)
	next.Incarnation = 2
	ix.ApplySnapshot([]coord.KeyPlacements{held(1, next)})
	if l := ix.read(t, q).Locations[l1a]; l.Generation != "2" {
		t.Errorf("after a new incarnation: %+v, want generation 2", l)
	}

	// a server that no snapshot had within StaleAfter is unknown
	q.StaleAfter = time.Second
	ix.now = func() time.Time { return time.Unix(2000, 0) }
	if m := ix.read(t, q).Servers[a]; !m.Unknown {
		t.Errorf("stale server: %+v", m)
	}
	if m := ix.read(t, Query{Keys: q.Keys, Servers: []string{"ns:e:none"}}).Servers["ns:e:none"]; !m.Unknown {
		t.Errorf("server that is not known: %+v", m)
	}
}

// countKV counts the calls and the keys of the changes of an index.
type countKV struct {
	kvblock.Index
	addKeys, evictKeys int
	failAdd, failEvict bool
}

func (c *countKV) Add(ctx context.Context, engineKeys, requestKeys []kvblock.BlockHash, entries []kvblock.PodEntry, g ...kvblock.EngineGeometry) error {
	if c.failAdd {
		return errors.New("add failed")
	}
	c.addKeys += len(requestKeys)
	return c.Index.Add(ctx, engineKeys, requestKeys, entries, g...)
}

func (c *countKV) Evict(ctx context.Context, keyType kvblock.KeyType, keys []kvblock.BlockHash, entries []kvblock.PodEntry) error {
	if c.failEvict {
		return errors.New("evict failed")
	}
	c.evictKeys += len(keys)
	return c.Index.Evict(ctx, keyType, keys, entries)
}

// A chunk with more placements than the limit of entries for each key of
// the index keeps all its placements, also after many snapshots.
func TestSharedStoreKeepsMorePlacementsThanTheKeyLimit(t *testing.T) {
	kv, err := kvblock.NewInMemoryIndex(nil) // 10 entries for each key
	if err != nil {
		t.Fatal(err)
	}
	s := newSharedStore(kv, TierNames{})
	s.fullEvery = time.Nanosecond // each snapshot writes all entries again
	const servers = 37
	ps := make([]Placement, 0, 2*servers+1)
	for i := range servers {
		id := fmt.Sprintf("ns:e:n%02d", i)
		ps = append(ps, Placement{Server: id, Tier: coord.TierL1}, Placement{Server: id, Tier: coord.TierL2, Backend: "disk"})
	}
	ps = append(ps, Placement{Tier: coord.TierL2, Backend: "fs_native", Shared: true})
	for range 5 {
		s.replaceAll(map[Key][]Placement{key(1): ps, key(2): ps[:3]})
	}
	got := s.getMany([]Key{key(1), key(2)})
	if len(got[0]) != len(ps) {
		t.Fatalf("key 1 has %d placements, want %d", len(got[0]), len(ps))
	}
	l1 := map[string]bool{}
	for _, p := range got[0] {
		if p.Tier == coord.TierL1 {
			l1[p.Server] = true
		}
	}
	if len(l1) != servers {
		t.Errorf("key 1 has an L1 placement for %d servers, want %d", len(l1), servers)
	}
	if len(got[1]) != 3 {
		t.Errorf("key 2 has %d placements, want 3", len(got[1]))
	}
	if s.len() != 2 {
		t.Errorf("len = %d, want 2", s.len())
	}
	// a lookup reads the pages of all keys, also after a key with no entry
	pre, err := s.getAll(context.Background(), []Key{key(1), key(9), key(2)})
	if err != nil {
		t.Fatal(err)
	}
	if len(pre[0]) != len(ps) || pre[1] != nil || len(pre[2]) != 3 {
		t.Errorf("getAll = %d, %v, %d placements", len(pre[0]), pre[1], len(pre[2]))
	}
	// fewer placements: the pages that are not necessary go
	s.replaceAll(map[Key][]Placement{key(1): ps[:2]})
	if got := s.getMany([]Key{key(1), key(2)}); len(got[0]) != 2 || got[1] != nil {
		t.Errorf("after the smaller snapshot: %+v", got)
	}
	if n := len(s.known); n != 1 {
		t.Errorf("the store records %d index keys, want 1", n)
	}
}

// A snapshot writes only its changes. A full write comes at each fullEvery.
func TestSharedStoreWritesOnlyChanges(t *testing.T) {
	kv := &countKV{Index: newKV(t)}
	s := newSharedStore(kv, TierNames{})
	now := time.Unix(1000, 0)
	s.now = func() time.Time { return now }
	snap := map[Key][]Placement{}
	for i := range 100 {
		snap[key(byte(i))] = []Placement{{Server: "ns:e:a", Tier: coord.TierL1}}
	}
	s.replaceAll(snap)
	if kv.addKeys != 100 || kv.evictKeys != 0 {
		t.Fatalf("first snapshot: %d keys added, %d removed, want 100 and 0", kv.addKeys, kv.evictKeys)
	}
	kv.addKeys = 0
	s.replaceAll(snap)
	if kv.addKeys != 0 || kv.evictKeys != 0 {
		t.Fatalf("equal snapshot: %d keys added, %d removed, want 0 and 0", kv.addKeys, kv.evictKeys)
	}
	// one key gets a placement, one key loses its placement, one key goes
	snap[key(1)] = append(snap[key(1)], Placement{Server: "ns:e:b", Tier: coord.TierL1})
	snap[key(2)] = []Placement{{Server: "ns:e:b", Tier: coord.TierL1}}
	delete(snap, key(3))
	s.replaceAll(snap)
	if kv.addKeys != 2 || kv.evictKeys != 2 {
		t.Fatalf("changed snapshot: %d keys added, %d removed, want 2 and 2", kv.addKeys, kv.evictKeys)
	}
	got := s.getMany([]Key{key(1), key(2), key(3), key(4)})
	if len(got[0]) != 2 || len(got[1]) != 1 || got[1][0].Server != "ns:e:b" || got[2] != nil || len(got[3]) != 1 {
		t.Errorf("after the changed snapshot: %+v", got)
	}
	// after fullEvery, all entries are written again
	kv.addKeys, kv.evictKeys = 0, 0
	now = now.Add(s.fullEvery)
	s.replaceAll(snap)
	if kv.addKeys != 99 || kv.evictKeys != 0 {
		t.Fatalf("full write: %d keys added, %d removed, want 99 and 0", kv.addKeys, kv.evictKeys)
	}
}

// A change that the index refuses is made again by the next snapshot.
func TestSharedStoreRepeatsAFailedChange(t *testing.T) {
	kv := &countKV{Index: newKV(t)}
	s := newSharedStore(kv, TierNames{})
	now := time.Unix(1000, 0)
	s.now = func() time.Time { return now }
	a := []Placement{{Server: "ns:e:a", Tier: coord.TierL1}}
	b := []Placement{{Server: "ns:e:b", Tier: coord.TierL1}}

	kv.failAdd = true
	s.replaceAll(map[Key][]Placement{key(1): a})
	kv.failAdd = false
	if got := s.getMany([]Key{key(1)}); got[0] != nil {
		t.Fatalf("the add failed but the key has %+v", got[0])
	}
	s.replaceAll(map[Key][]Placement{key(1): a})
	if got := s.getMany([]Key{key(1)}); len(got[0]) != 1 {
		t.Fatalf("the add was not made again: %+v", got[0])
	}
	now = now.Add(time.Second)
	s.replaceAll(map[Key][]Placement{key(1): a}) // the first full write that has no failure

	kv.failEvict = true
	s.replaceAll(map[Key][]Placement{key(1): b})
	kv.failEvict = false
	if got := s.getMany([]Key{key(1)}); len(got[0]) != 2 {
		t.Fatalf("the removal failed: want the old and the new placement, got %+v", got[0])
	}
	s.replaceAll(map[Key][]Placement{key(1): b})
	if got := s.getMany([]Key{key(1)}); len(got[0]) != 1 || got[0][0].Server != "ns:e:b" {
		t.Fatalf("the removal was not made again: %+v", got[0])
	}
}
