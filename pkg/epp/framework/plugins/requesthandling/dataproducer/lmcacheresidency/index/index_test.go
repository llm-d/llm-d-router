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

	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/coord"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/hash"
)

const (
	model = "/models/x"
	rank1 = 0x01000100
)

func digest(i byte) hash.Digest {
	var d hash.Digest
	d[0] = i
	return d
}

func key(i byte) Key {
	return Key{ModelName: model, KVRank: rank1, ObjectGroup: 0, Hash: digest(i)}
}

func entry(i byte, size int64) coord.EventEntry {
	return coord.EventEntry{Key: coord.ObjectKey{ChunkHashHex: digest(i).Hex(), ModelName: model, KVRank: rank1}, SizeBytes: size}
}

func batch(server string, inc, seq int64, kind coord.EventType, tier coord.Tier, backend string, shared bool, entries ...coord.EventEntry) coord.EventBatch {
	return coord.EventBatch{InstanceID: server, Incarnation: inc, Seq: seq, EventType: kind, Tier: tier, Backend: backend, Shared: shared, Entries: entries}
}

func newTestIndex(t *testing.T) (*Index, *time.Time) {
	t.Helper()
	now := time.Unix(1000, 0)
	ix := New(newKV(t), TierNames{})
	ix.now = func() time.Time { return now }
	return ix, &now
}

// placements returns the placements of one key.
func (ix *Index) placements(k Key) ([]Placement, bool) {
	ps := ix.st.getMany([]Key{k})[0]
	return ps, len(ps) > 0
}

// tiers is LookupByTier with no time limit. The test fails on an error.
func (ix *Index) tiers(t *testing.T, q Query) map[string]TierMatch {
	t.Helper()
	m, err := ix.LookupByTier(context.Background(), q)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// getMany returns the placements of every key, in the order of keys.
func (s *sharedStore) getMany(keys []Key) [][]Placement {
	hashes := hashesOf(keys)
	found, err := s.lookupAll(context.Background(), hashes)
	if err != nil {
		panic(err)
	}
	out := make([][]Placement, len(keys))
	for i, h := range hashes {
		for _, e := range found[h] {
			if p, ok := s.placementFrom(e); ok {
				out[i] = append(out[i], p)
			}
		}
	}
	return out
}

func (s *sharedStore) store(k Key, p Placement) { s.storeMany([]Key{k}, p) }

func (s *sharedStore) remove(k Key, server string, tier coord.Tier, backend string) {
	s.removeMany([]Key{k}, server, tier, backend)
}

func TestGateRules(t *testing.T) {
	ix, _ := newTestIndex(t)
	s := "ns:eng:node1"
	if r := ix.ApplyBatch(batch(s, 1, 5, coord.EventStore, coord.TierL1, "dram", false, entry(1, 10))); r != Applied {
		t.Fatalf("first batch at seq 5 should apply without a gap mark, got %v", r)
	}
	if ix.Server(s).Incomplete {
		t.Fatal("first sight at seq > 1 must not mark the server incomplete")
	}
	if r := ix.ApplyBatch(batch(s, 1, 5, coord.EventStore, coord.TierL1, "dram", false, entry(2, 10))); r != Duplicate {
		t.Fatalf("duplicate seq must be discarded, got %v", r)
	}
	if _, ok := ix.placements(key(2)); ok {
		t.Fatal("discarded batch must not add placements")
	}
	if r := ix.ApplyBatch(batch(s, 1, 8, coord.EventStore, coord.TierL1, "dram", false, entry(3, 10))); r != AppliedWithGap {
		t.Fatalf("seq 6,7 skipped: expect AppliedWithGap, got %v", r)
	}
	if !ix.Server(s).Incomplete {
		t.Fatal("gap must mark the server incomplete")
	}
	if r := ix.ApplyBatch(batch(s, 0, 9, coord.EventStore, coord.TierL1, "dram", false, entry(4, 10))); r != StaleIncarnation {
		t.Fatalf("older incarnation must be discarded, got %v", r)
	}
	// store an L2 placement too, then a new incarnation: L1 goes, L2 stays
	ix.ApplyBatch(batch(s, 1, 9, coord.EventStore, coord.TierL2, "fs_native", false, entry(1, 20)))
	if r := ix.ApplyBatch(batch(s, 2, 1, coord.EventStore, coord.TierL1, "dram", false, entry(5, 10))); r != Applied {
		t.Fatalf("new incarnation batch must apply, got %v", r)
	}
	st := ix.Server(s)
	if st.Incarnation != 2 || st.Incomplete {
		t.Fatalf("restart must reset incarnation and the incomplete mark: %+v", st)
	}
	p, _ := ix.placements(key(1))
	if len(p) != 1 || p[0].Tier != coord.TierL2 {
		t.Fatalf("after a new incarnation only the L2 placement of key 1 must remain, got %+v", p)
	}
	if _, ok := ix.placements(key(3)); ok {
		t.Fatal("L1 placement from the old incarnation must be gone")
	}
	if _, ok := ix.placements(key(5)); !ok {
		t.Fatal("L1 placement from the new incarnation must be present")
	}
}

func TestStoreDeleteConfig(t *testing.T) {
	ix, _ := newTestIndex(t)
	s := "ns:eng:node1"
	ix.ApplyBatch(coord.EventBatch{InstanceID: s, Incarnation: 1, Seq: 1, EventType: coord.EventConfig, Tier: coord.TierL1, Backend: "dram", CapacityBytes: 100})
	ix.ApplyBatch(batch(s, 1, 2, coord.EventStore, coord.TierL1, "dram", false, entry(1, 30), entry(2, 30)))
	ix.ApplyBatch(batch(s, 1, 3, coord.EventDelete, coord.TierL1, "dram", false, entry(1, 0)))
	if st := ix.Server(s); st.LastSeq != 3 {
		t.Fatalf("last seq = %d, want 3: a config batch has a sequence number", st.LastSeq)
	}
	if _, ok := ix.placements(key(1)); ok {
		t.Fatal("deleted key must have no placement")
	}
	if _, ok := ix.placements(key(2)); !ok {
		t.Fatal("key 2 must remain")
	}
}

func TestLookupNeedsEveryRankAndGroup(t *testing.T) {
	ix, _ := newTestIndex(t)
	s := "ns:eng:node1"
	k0r0 := Key{ModelName: model, KVRank: coord.KVRank(2, 0, 2, 0), Hash: digest(0)}
	k0r1 := Key{ModelName: model, KVRank: coord.KVRank(2, 1, 2, 1), Hash: digest(0)}
	ix.ApplyBatch(batch(s, 1, 1, coord.EventStore, coord.TierL1, "dram", false,
		coord.EventEntry{Key: coord.ObjectKey{ChunkHashHex: digest(0).Hex(), ModelName: model, KVRank: k0r0.KVRank}, SizeBytes: 1}))
	q := Query{Keys: [][]Key{{k0r0, k0r1}}, Servers: []string{s}}
	if got := ix.tiers(t, q)[s]; got.Chunks["cpu"] != 0 || got.ReadOrder != 0 {
		t.Fatalf("one rank missing: chunk must not count, got %+v", got)
	}
	ix.ApplyBatch(batch(s, 1, 2, coord.EventStore, coord.TierL1, "dram", false,
		coord.EventEntry{Key: coord.ObjectKey{ChunkHashHex: digest(0).Hex(), ModelName: model, KVRank: k0r1.KVRank}, SizeBytes: 1}))
	if got := ix.tiers(t, q)[s]; got.Chunks["cpu"] != 1 || got.ReadOrder != 1 {
		t.Fatalf("both ranks present: chunk must count, got %+v", got)
	}
}

func TestSnapshotReplacesAndMarksSeen(t *testing.T) {
	ix, now := newTestIndex(t)
	s := "ns:eng:node1"
	ix.ApplyBatch(batch(s, 1, 1, coord.EventStore, coord.TierL1, "dram", false, entry(9, 1)))
	snap := []coord.KeyPlacements{{
		Key:        coord.ObjectKey{ChunkHashHex: digest(1).Hex(), ModelName: model, KVRank: rank1},
		Placements: []coord.Placement{{InstanceID: s, Incarnation: 1, Tier: coord.TierL2, Backend: "fs_native", SizeBytes: 5}},
	}}
	*now = now.Add(10 * time.Second)
	ix.ApplySnapshot(snap)
	if _, ok := ix.placements(key(9)); ok {
		t.Fatal("snapshot must replace the key map")
	}
	p, ok := ix.placements(key(1))
	if !ok || p[0].Tier != coord.TierL2 {
		t.Fatalf("snapshot placement missing: %+v", p)
	}
	if ix.Server(s).LastSeen != *now {
		t.Fatal("snapshot must mark servers with placements as seen")
	}
	// a newer incarnation seen first in a snapshot restarts the stream's sequence
	snap[0].Placements[0].Incarnation = 2
	ix.ApplySnapshot(snap)
	if st := ix.Server(s); st.Incarnation != 2 || st.LastSeq != 0 {
		t.Fatalf("snapshot with a newer incarnation must reset the sequence: %+v", st)
	}
	if r := ix.ApplyBatch(batch(s, 2, 1, coord.EventStore, coord.TierL1, "dram", false, entry(3, 1))); r != Applied {
		t.Fatalf("first batch of the new incarnation must apply, got %s", r)
	}
}

func TestStaleServer(t *testing.T) {
	ix, now := newTestIndex(t)
	s := "ns:eng:node1"
	ix.ApplyBatch(batch(s, 1, 1, coord.EventStore, coord.TierL1, "dram", false, entry(0, 1)))
	q := Query{Keys: [][]Key{{key(0)}}, Servers: []string{s}, StaleAfter: 30 * time.Second}
	if m := ix.tiers(t, q)[s]; m.Unknown || m.Chunks["cpu"] != 1 {
		t.Fatalf("fresh server: %+v", m)
	}
	*now = now.Add(time.Minute)
	if m := ix.tiers(t, q)[s]; !m.Unknown || len(m.Chunks) != 0 {
		t.Fatalf("stale server must be unknown with no tiers: %+v", m)
	}
}

func TestNodeFromInstance(t *testing.T) {
	ix, _ := newTestIndex(t)
	ix.SetInstances([]coord.Instance{
		{InstanceID: "ns:eng:gc8367a", IP: "10.0.0.186", Metadata: map[string]any{}},
		{InstanceID: "other", IP: "10.0.0.2", Metadata: map[string]any{"node": "nodeZ"}},
	})
	if got := ix.Server("ns:eng:gc8367a").Node; got != "gc8367a" {
		t.Fatalf("node from instance_id suffix = %q", got)
	}
	if got := ix.Server("other").Node; got != "nodeZ" {
		t.Fatalf("node from metadata = %q", got)
	}
	if got := ix.ServerForNode("gc8367a"); got != "ns:eng:gc8367a" {
		t.Fatalf("ServerForNode = %q", got)
	}
	if got := ix.ServerForIP("10.0.0.2"); got != "other" {
		t.Fatalf("ServerForIP = %q", got)
	}
}

func TestSnapshotClearsAnOlderGapOnly(t *testing.T) {
	ix, now := newTestIndex(t)
	s := "ns:eng:node1"
	ix.ApplyBatch(batch(s, 1, 1, coord.EventStore, coord.TierL1, "dram", false, entry(1, 10)))
	beforeGap := *now
	*now = now.Add(time.Second)
	if r := ix.ApplyBatch(batch(s, 1, 4, coord.EventStore, coord.TierL1, "dram", false, entry(2, 10))); r != AppliedWithGap {
		t.Fatalf("seq 2,3 skipped: expect AppliedWithGap, got %v", r)
	}
	// a snapshot that was read before the gap can miss what the gap lost
	ix.ApplySnapshotAt(nil, beforeGap)
	if !ix.Server(s).Incomplete {
		t.Fatal("a snapshot read before the gap must keep the incomplete mark")
	}
	// a snapshot that was read after the gap holds it
	*now = now.Add(time.Second)
	ix.ApplySnapshot(nil)
	if ix.Server(s).Incomplete {
		t.Fatal("a snapshot read after the gap must clear the incomplete mark")
	}
	// the stream continues after the snapshot without a new mark
	if r := ix.ApplyBatch(batch(s, 1, 5, coord.EventStore, coord.TierL1, "dram", false, entry(3, 10))); r != Applied {
		t.Fatalf("the next seq after the snapshot must apply, got %v", r)
	}
}
