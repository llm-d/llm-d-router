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

func TestLookupByTier(t *testing.T) {
	ix, _ := newTestIndex(t)
	a, b := "ns:e:a", "ns:e:b"
	shared := onL2(a, "fs_native", true)
	ix.ApplySnapshot([]coord.KeyPlacements{
		// prompt 1: chunks 1,2,3 in L1 of a and in the shared L2
		held(1, onL1(a), shared), held(2, onL1(a), shared), held(3, onL1(a), shared),
		// prompt 2: chunks 11,12 only in L1 of a; chunks 13,14 only in the shared L2
		held(11, onL1(a)), held(12, onL1(a)), held(13, shared), held(14, shared),
		held(99, onL1(b)),
	})

	q := Query{Keys: [][]Key{{key(1)}, {key(2)}, {key(3)}, {key(4)}}, Servers: []string{a, b}, L2Order: []string{"fs_native"}}
	got := ix.tiers(t, q)
	if m := got[a]; m.Chunks["cpu"] != 3 || m.Chunks["shared_storage"] != 3 || m.ReadOrder != 3 {
		t.Errorf("prompt 1, server a: %+v", m)
	}
	if m := got[b]; m.Chunks["cpu"] != 0 || m.Chunks["shared_storage"] != 3 || m.ReadOrder != 3 {
		t.Errorf("prompt 1, server b: %+v", m)
	}

	q.Keys = [][]Key{{key(11)}, {key(12)}, {key(13)}, {key(14)}}
	got = ix.tiers(t, q)
	if m := got[a]; m.Chunks["cpu"] != 2 || m.Chunks["shared_storage"] != 0 || m.ReadOrder != 4 {
		t.Errorf("prompt 2, server a: %+v", m)
	}
	if m := got[b]; m.Chunks["cpu"] != 0 || m.Chunks["shared_storage"] != 0 || m.ReadOrder != 0 {
		t.Errorf("prompt 2, server b: %+v", m)
	}

	// an L2 backend that is not in the order does not count
	q.Keys = [][]Key{{key(1)}}
	q.L2Order = []string{"other"}
	if m := ix.tiers(t, q)[b]; m.Chunks["shared_storage"] != 0 {
		t.Errorf("backend not in L2Order: %+v", m)
	}

	// a server that no snapshot had within StaleAfter is unknown
	q.L2Order = nil
	q.StaleAfter = time.Second
	ix.now = func() time.Time { return time.Unix(2000, 0) }
	if m := ix.tiers(t, q)[a]; !m.Unknown {
		t.Errorf("stale server: %+v", m)
	}
	if m := ix.tiers(t, Query{Keys: q.Keys, Servers: []string{"ns:e:none"}})["ns:e:none"]; !m.Unknown {
		t.Errorf("server that is not known: %+v", m)
	}
}
