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
	"testing"
	"time"

	"k8s.io/apimachinery/pkg/util/sets"

	attrlmcache "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/lmcache"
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

// bothIndexes runs f on an index with the map store and on an index with the
// shared store.
func bothIndexes(t *testing.T, f func(t *testing.T, ix *Index)) {
	t.Helper()
	now := time.Unix(1000, 0)
	t.Run("map", func(t *testing.T) {
		ix := New()
		ix.now = func() time.Time { return now }
		f(t, ix)
	})
	t.Run("shared", func(t *testing.T) {
		ix := NewShared(newKV(t), TierNames{})
		ix.now = func() time.Time { return now }
		f(t, ix)
	})
}

func TestSharedStore(t *testing.T) {
	kv := newKV(t)
	s := newSharedStore(kv, TierNames{})
	s.store(key(1), Placement{Server: "ns:e:a", Tier: coord.TierL1})
	s.store(key(1), Placement{Server: "ns:e:a", Tier: coord.TierL2, Backend: "fs_native", Shared: true})
	s.store(key(2), Placement{Server: "ns:e:a", Tier: coord.TierL1})
	s.store(key(2), Placement{Server: "ns:e:b", Tier: coord.TierL1})
	s.store(key(3), Placement{Server: "ns:e:b", Tier: coord.TierL2, Backend: "disk"})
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
	found, err := kv.Lookup(context.Background(), []kvblock.BlockHash{chunkKeyHash(key(1))}, sets.New[string]())
	if err != nil {
		t.Fatal(err)
	}
	ids := map[string]string{}
	for _, e := range found[chunkKeyHash(key(1))] {
		ids[e.PodIdentifier] = e.DeviceTier
	}
	if ids["node:ns:e:a"] != "cpu" || ids["pool:fs_native"] != "shared_storage" {
		t.Errorf("index entries = %v", ids)
	}

	if _, ok := s.remove(key(1), "ns:e:a", coord.TierL1, ""); !ok {
		t.Error("remove of the L1 placement: not removed")
	}
	if _, ok := s.remove(key(1), "ns:e:a", coord.TierL1, ""); ok {
		t.Error("second remove: removed again")
	}
	if got := s.getMany([]Key{key(1)})[0]; len(got) != 1 || !got[0].Shared {
		t.Errorf("after the remove of L1: %+v", got)
	}
	if _, ok := s.remove(key(1), "ns:e:b", coord.TierL2, "fs_native"); !ok {
		t.Error("remove of the shared L2 placement by another server: not removed")
	}
	if s.len() != 2 {
		t.Errorf("len = %d after the last placement of a key went, want 2", s.len())
	}

	s.dropTier("ns:e:a", coord.TierL1)
	if got := s.getMany([]Key{key(2)})[0]; len(got) != 1 || got[0].Server != "ns:e:b" {
		t.Errorf("after dropTier of server a: %+v", got)
	}

	s.replaceAll(map[Key][]Placement{
		key(3): {{Server: "ns:e:b", Tier: coord.TierL1}},
		key(4): {{Server: "ns:e:a", Tier: coord.TierL1}},
	})
	got = s.getMany([]Key{key(2), key(3), key(4)})
	if got[0] != nil {
		t.Errorf("key 2 is not in the snapshot but stays: %+v", got[0])
	}
	if len(got[1]) != 1 || got[1][0].Tier != coord.TierL1 {
		t.Errorf("key 3 after the snapshot: %+v", got[1])
	}
	if len(got[2]) != 1 {
		t.Errorf("key 4 after the snapshot: %+v", got[2])
	}
	if s.len() != 2 {
		t.Errorf("len = %d after the snapshot, want 2", s.len())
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
	s.store(key(1), Placement{Server: "ns:e:a", Tier: coord.TierL1})
	found, err := kv.Lookup(ctx, []kvblock.BlockHash{22}, sets.New("10.0.0.5:8000"))
	if err != nil {
		t.Fatal(err)
	}
	if len(found[22]) != 1 || found[22][0].PodIdentifier != "10.0.0.5:8000" {
		t.Errorf("block key lookup = %+v", found)
	}
	// a pod filter does not return the scoped entry of a chunk key
	found, err = kv.Lookup(ctx, []kvblock.BlockHash{chunkKeyHash(key(1))}, sets.New("10.0.0.5:8000"))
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

func TestGateRulesBothStores(t *testing.T) {
	bothIndexes(t, func(t *testing.T, ix *Index) {
		a := "ns:e:a"
		if r := ix.ApplyBatch(batch(a, 1, 1, coord.EventStore, coord.TierL1, "", false, entry(1, 10), entry(2, 10))); r != Applied {
			t.Fatalf("first batch: %s", r)
		}
		if r := ix.ApplyBatch(batch(a, 1, 1, coord.EventStore, coord.TierL1, "", false, entry(3, 10))); r != Duplicate {
			t.Fatalf("same seq: %s", r)
		}
		if r := ix.ApplyBatch(batch(a, 1, 2, coord.EventStore, coord.TierL2, "fs_native", true, entry(1, 10))); r != Applied {
			t.Fatalf("L2 store: %s", r)
		}
		if r := ix.ApplyBatch(batch(a, 1, 3, coord.EventDelete, coord.TierL1, "", false, entry(2, 10))); r != Applied {
			t.Fatalf("delete: %s", r)
		}
		if st := ix.Stats(); st.Keys != 1 {
			t.Fatalf("keys = %d, want 1", st.Keys)
		}
		// a new incarnation drops L1 and keeps L2
		if r := ix.ApplyBatch(batch(a, 2, 1, coord.EventStore, coord.TierL1, "", false, entry(5, 10))); r != Applied {
			t.Fatalf("new incarnation: %s", r)
		}
		m := ix.LookupByTier(Query{Keys: [][]Key{{key(1)}}, Servers: []string{a}})[a]
		if m.Chunks["cpu"] != 0 || m.Chunks["shared_storage"] != 1 || m.ReadOrder != 1 {
			t.Errorf("after the restart: %+v", m)
		}
	})
}

func TestSnapshotBothStores(t *testing.T) {
	bothIndexes(t, func(t *testing.T, ix *Index) {
		a := "ns:e:a"
		ix.ApplyBatch(batch(a, 1, 1, coord.EventStore, coord.TierL1, "", false, entry(1, 10), entry(2, 10)))
		readAt := ix.BeginSnapshot()
		// stored during the read: the snapshot does not have it
		ix.ApplyBatch(batch(a, 1, 2, coord.EventStore, coord.TierL1, "", false, entry(7, 10)))
		// deleted during the read: the snapshot still has it
		ix.ApplyBatch(batch(a, 1, 3, coord.EventDelete, coord.TierL1, "", false, entry(2, 10)))
		snap := []coord.KeyPlacements{
			{Key: entry(2, 0).Key, Placements: []coord.Placement{{InstanceID: a, Incarnation: 1, Tier: coord.TierL1, SizeBytes: 10}}},
			{Key: entry(3, 0).Key, Placements: []coord.Placement{{InstanceID: a, Incarnation: 1, Tier: coord.TierL1, SizeBytes: 10}}},
		}
		ix.ApplySnapshotAt(snap, readAt)
		for i, want := range map[byte]bool{1: false, 2: false, 3: true, 7: true} {
			_, ok := ix.placements(key(i))
			if ok != want {
				t.Errorf("key %d present = %v, want %v", i, ok, want)
			}
		}
		if st := ix.Stats(); st.Keys != 2 {
			t.Errorf("keys = %d, want 2", st.Keys)
		}
	})
}

func TestLookupByTier(t *testing.T) {
	bothIndexes(t, func(t *testing.T, ix *Index) {
		a, b := "ns:e:a", "ns:e:b"
		// prompt 1: chunks 1,2,3 in L1 of a and in the shared L2
		ix.ApplyBatch(batch(a, 1, 1, coord.EventStore, coord.TierL1, "", false, entry(1, 1), entry(2, 1), entry(3, 1)))
		ix.ApplyBatch(batch(a, 1, 2, coord.EventStore, coord.TierL2, "fs_native", true, entry(1, 1), entry(2, 1), entry(3, 1)))
		// prompt 2: chunks 11,12 only in L1 of a; chunks 13,14 only in the shared L2
		ix.ApplyBatch(batch(a, 1, 3, coord.EventStore, coord.TierL1, "", false, entry(11, 1), entry(12, 1)))
		ix.ApplyBatch(batch(a, 1, 4, coord.EventStore, coord.TierL2, "fs_native", true, entry(13, 1), entry(14, 1)))
		ix.ApplyBatch(batch(b, 1, 1, coord.EventStore, coord.TierL1, "", false, entry(99, 1)))

		q := Query{Keys: [][]Key{{key(1)}, {key(2)}, {key(3)}, {key(4)}}, Servers: []string{a, b}, L2Order: []string{"fs_native"}}
		got := ix.LookupByTier(q)
		if m := got[a]; m.Chunks["cpu"] != 3 || m.Chunks["shared_storage"] != 3 || m.ReadOrder != 3 {
			t.Errorf("prompt 1, server a: %+v", m)
		}
		if m := got[b]; m.Chunks["cpu"] != 0 || m.Chunks["shared_storage"] != 3 || m.ReadOrder != 3 {
			t.Errorf("prompt 1, server b: %+v", m)
		}

		q.Keys = [][]Key{{key(11)}, {key(12)}, {key(13)}, {key(14)}}
		got = ix.LookupByTier(q)
		if m := got[a]; m.Chunks["cpu"] != 2 || m.Chunks["shared_storage"] != 0 || m.ReadOrder != 4 {
			t.Errorf("prompt 2, server a: %+v", m)
		}
		if m := got[b]; m.Chunks["cpu"] != 0 || m.Chunks["shared_storage"] != 0 || m.ReadOrder != 0 {
			t.Errorf("prompt 2, server b: %+v", m)
		}

		// an L2 backend that is not in the order does not count
		q.Keys = [][]Key{{key(1)}}
		q.L2Order = []string{"other"}
		if m := ix.LookupByTier(q)[b]; m.Chunks["shared_storage"] != 0 {
			t.Errorf("backend not in L2Order: %+v", m)
		}

		// a server with no event within StaleAfter is unknown
		q.L2Order = nil
		q.StaleAfter = time.Second
		later := time.Unix(2000, 0)
		ix.now = func() time.Time { return later }
		if m := ix.LookupByTier(q)[a]; !m.Unknown {
			t.Errorf("stale server: %+v", m)
		}
		if m := ix.LookupByTier(Query{Keys: q.Keys, Servers: []string{"ns:e:none"}})["ns:e:none"]; !m.Unknown {
			t.Errorf("server that is not known: %+v", m)
		}
	})
}

// A server restarts while a snapshot is read. The pages were read before the
// restart, so they hold the L1 placements of the old incarnation. The first
// batch of the new incarnation arrives before the snapshot is applied.
func TestSnapshotDropsL1OfAnOlderIncarnation(t *testing.T) {
	bothIndexes(t, func(t *testing.T, ix *Index) {
		a := "ns:e:a"
		l1 := Compartment{Tier: coord.TierL1}
		l2 := Compartment{Tier: coord.TierL2, Backend: "fs_native"}
		ix.ApplyBatch(batch(a, 1, 1, coord.EventStore, coord.TierL1, "", false, entry(1, 10), entry(2, 10)))
		ix.ApplyBatch(batch(a, 1, 2, coord.EventStore, coord.TierL2, "fs_native", true, entry(1, 10)))
		readAt := ix.BeginSnapshot()
		// the pages are read here, before the restart
		snap := []coord.KeyPlacements{
			{Key: entry(1, 0).Key, Placements: []coord.Placement{
				{InstanceID: a, Incarnation: 1, Tier: coord.TierL1, SizeBytes: 10},
				{InstanceID: a, Incarnation: 1, Tier: coord.TierL2, Backend: "fs_native", Shared: true, SizeBytes: 10},
			}},
			{Key: entry(2, 0).Key, Placements: []coord.Placement{{InstanceID: a, Incarnation: 1, Tier: coord.TierL1, SizeBytes: 10}}},
		}
		// the restart: the first batch of incarnation 2
		if r := ix.ApplyBatch(batch(a, 2, 1, coord.EventStore, coord.TierL1, "", false, entry(5, 10))); r != Applied {
			t.Fatalf("new incarnation: %s", r)
		}
		ix.ApplySnapshotAt(snap, readAt)

		if _, ok := ix.placements(key(2)); ok {
			t.Error("an L1 chunk of the old incarnation must not come back")
		}
		if _, ok := ix.placements(key(5)); !ok {
			t.Error("a chunk stored by the new incarnation must stay")
		}
		q := Query{Keys: [][]Key{{key(1)}}, Servers: []string{a}, L2Order: []string{"fs_native"}}
		if m := ix.LookupByTier(q)[a]; m.Chunks["cpu"] != 0 || m.Chunks["shared_storage"] != 1 {
			t.Errorf("chunk 1 must be in L2 only: %+v", m)
		}
		if m := ix.Lookup(q)[a]; len(m.Tiers) != 1 || m.Tiers[0] != attrlmcache.TierL2 {
			t.Errorf("Lookup of chunk 1 = %+v, want L2", m)
		}
		s := ix.Server(a)
		if s.Incarnation != 2 {
			t.Errorf("incarnation = %d, want 2", s.Incarnation)
		}
		if s.Used[l1] != 10 || s.Used[l2] != 10 {
			t.Errorf("used L1 = %d, L2 = %d, want 10 and 10", s.Used[l1], s.Used[l2])
		}
	})
}
