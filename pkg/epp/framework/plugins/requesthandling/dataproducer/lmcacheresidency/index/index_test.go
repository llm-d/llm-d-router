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
	"fmt"
	"strings"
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

// wire is the directory form of key(i).
func wire(i byte) coord.ObjectKey {
	return coord.ObjectKey{ChunkHashHex: digest(i).Hex(), ModelName: model, KVRank: rank1}
}

// onL1 is an L1 placement of the server.
func onL1(server string) coord.Placement {
	return coord.Placement{InstanceID: server, Incarnation: 1, Tier: coord.TierL1}
}

// onL2 is an L2 placement that the server reported.
func onL2(server, backend string, shared bool) coord.Placement {
	return coord.Placement{InstanceID: server, Incarnation: 1, Tier: coord.TierL2, Backend: backend, Shared: shared}
}

// held is one entry of a snapshot: key(i) with its placements.
func held(i byte, ps ...coord.Placement) coord.KeyPlacements {
	return coord.KeyPlacements{Key: wire(i), Placements: ps}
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

// read is LookupPlacements with no time limit. The test fails on an error.
func (ix *Index) read(t *testing.T, q Query) *Readable {
	t.Helper()
	r, err := ix.LookupPlacements(context.Background(), q)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

// runs gives the runs of a location as text, for example "0-2 3-4": the
// chunks 0 and 1, and the chunk 3.
func (r *Readable) runs(location string) string {
	var out []string
	for _, run := range r.Runs {
		if run.Location == location {
			out = append(out, fmt.Sprintf("%d-%d", run.Start, run.End))
		}
	}
	return strings.Join(out, " ")
}

// getMany returns the placements of every key, in the order of keys. It
// reads each key by itself, so a key with no entry does not stop the read.
func (s *sharedStore) getMany(keys []Key) [][]Placement {
	out := make([][]Placement, len(keys))
	for i, k := range keys {
		ps, err := s.getAll(context.Background(), []Key{k})
		if err != nil {
			panic(err)
		}
		out[i] = ps[0]
	}
	return out
}

func TestLookupNeedsEveryRankAndGroup(t *testing.T) {
	ix, _ := newTestIndex(t)
	s := "ns:eng:node1"
	k0r0 := Key{ModelName: model, KVRank: coord.KVRank(2, 0, 2, 0), Hash: digest(0)}
	k0r1 := Key{ModelName: model, KVRank: coord.KVRank(2, 1, 2, 1), Hash: digest(0)}
	r0 := coord.KeyPlacements{Key: coord.ObjectKey{ChunkHashHex: digest(0).Hex(), ModelName: model, KVRank: k0r0.KVRank}, Placements: []coord.Placement{onL1(s)}}
	r1 := coord.KeyPlacements{Key: coord.ObjectKey{ChunkHashHex: digest(0).Hex(), ModelName: model, KVRank: k0r1.KVRank}, Placements: []coord.Placement{onL1(s)}}
	ix.ApplySnapshot([]coord.KeyPlacements{r0})
	q := Query{Keys: [][]Key{{k0r0, k0r1}}, Servers: []string{s}}
	if got := ix.read(t, q); len(got.Runs) != 0 || len(got.Servers[s].Order) != 0 {
		t.Fatalf("one rank missing: chunk must not count, got %+v", got)
	}
	ix.ApplySnapshot([]coord.KeyPlacements{r0, r1})
	if got := ix.read(t, q); got.runs(l1Location(s)) != "0-1" || len(got.Servers[s].Order) != 1 {
		t.Fatalf("both ranks present: chunk must count, got %+v", got)
	}
}

func TestSnapshotReplacesAndMarksSeen(t *testing.T) {
	ix, now := newTestIndex(t)
	s := "ns:eng:node1"
	ix.ApplySnapshot([]coord.KeyPlacements{held(9, onL1(s))})
	*now = now.Add(10 * time.Second)
	ix.ApplySnapshot([]coord.KeyPlacements{held(1, onL2(s, "fs_native", false))})
	if _, ok := ix.placements(key(9)); ok {
		t.Fatal("snapshot must replace the placements")
	}
	p, ok := ix.placements(key(1))
	if !ok || p[0].Tier != coord.TierL2 {
		t.Fatalf("snapshot placement missing: %+v", p)
	}
	if ix.Server(s).LastSeen != *now {
		t.Fatal("snapshot must mark servers with placements as seen")
	}
	if got := ix.Models(); len(got) != 1 || got[0] != model {
		t.Fatalf("models = %v", got)
	}
	if got := ix.L2Backends(); len(got) != 1 || got[0] != "fs_native" {
		t.Fatalf("L2 backends = %v", got)
	}
	// a key with a hash that is not 32 bytes is not kept
	ix.ApplySnapshot([]coord.KeyPlacements{{Key: coord.ObjectKey{ChunkHashHex: "zz", ModelName: model}, Placements: []coord.Placement{onL1(s)}}})
	if st := ix.Stats(); st.Keys != 0 {
		t.Fatalf("keys = %d, want 0", st.Keys)
	}
}

func TestStaleServer(t *testing.T) {
	ix, now := newTestIndex(t)
	s := "ns:eng:node1"
	ix.ApplySnapshot([]coord.KeyPlacements{held(0, onL1(s))})
	q := Query{Keys: [][]Key{{key(0)}}, Servers: []string{s}, StaleAfter: 30 * time.Second}
	if r := ix.read(t, q); r.Servers[s].Unknown || r.runs(l1Location(s)) != "0-1" {
		t.Fatalf("fresh server: %+v", r)
	}
	*now = now.Add(time.Minute)
	if r := ix.read(t, q); !r.Servers[s].Unknown || len(r.Runs) != 0 {
		t.Fatalf("stale server must be unknown with no runs: %+v", r)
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

// Two ids on one node: the lookup by node returns the server seen last, and
// the result is the same for each call. A server that left is removed.
func TestServerForNodeWithTwoIDs(t *testing.T) {
	ix := New(newKV(t), TierNames{})
	now := time.Unix(1000, 0)
	ix.now = func() time.Time { return now }
	oldID, newID := "ns:old:n1", "ns:new:n1"
	ix.SetInstances([]coord.Instance{{InstanceID: oldID, IP: "10.0.0.1"}})
	now = now.Add(time.Minute)
	ix.SetInstances([]coord.Instance{{InstanceID: newID, IP: "10.0.0.1"}})
	for range 50 {
		if got := ix.ServerForNode("n1"); got != newID {
			t.Fatalf("ServerForNode = %q, want %q", got, newID)
		}
		if got := ix.ServerForIP("10.0.0.1"); got != newID {
			t.Fatalf("ServerForIP = %q, want %q", got, newID)
		}
	}
	now = now.Add(serverRetention)
	ix.SetInstances([]coord.Instance{{InstanceID: newID, IP: "10.0.0.1"}})
	if ix.Server(oldID) != nil {
		t.Errorf("the server %q left but stays in the index", oldID)
	}
	if ix.Server(newID) == nil {
		t.Errorf("the server %q is in the registry but was removed", newID)
	}
}
