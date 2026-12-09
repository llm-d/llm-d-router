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
	"testing"
	"time"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/coord"
)

const snapServer = "ns:eng:node1"

func snapKey(i byte) coord.KeyPlacements {
	return coord.KeyPlacements{
		Key:        coord.ObjectKey{ChunkHashHex: digest(i).Hex(), ModelName: model, KVRank: rank1},
		Placements: []coord.Placement{{InstanceID: snapServer, Incarnation: 1, Tier: coord.TierL1, Backend: "dram", SizeBytes: 10}},
	}
}

// A delete and a store arrive while a paged snapshot is read, after a
// sequence gap. The snapshot holds the deleted chunk and not the stored one.
func TestSnapshotKeepsEventsOfItsRead(t *testing.T) {
	ix, now := newTestIndex()
	s := snapServer
	dram := Compartment{Tier: coord.TierL1, Backend: "dram"}
	ix.ApplyBatch(batch(s, 1, 1, coord.EventStore, coord.TierL1, "dram", false, entry(1, 10)))
	*now = now.Add(time.Second)
	if r := ix.ApplyBatch(batch(s, 1, 4, coord.EventStore, coord.TierL1, "dram", false, entry(2, 10))); r != AppliedWithGap {
		t.Fatalf("expect a gap, got %v", r)
	}
	*now = now.Add(time.Second)
	readAt := ix.BeginSnapshot()
	// the pages are read here: they hold chunks 1 and 2
	pages := []coord.KeyPlacements{snapKey(1), snapKey(2)}
	*now = now.Add(time.Second)
	ix.ApplyBatch(batch(s, 1, 5, coord.EventDelete, coord.TierL1, "dram", false, entry(1, 10)))
	ix.ApplyBatch(batch(s, 1, 6, coord.EventStore, coord.TierL1, "dram", false, entry(3, 7)))
	// a store of a chunk that the snapshot holds must not count its bytes twice
	ix.ApplyBatch(batch(s, 1, 7, coord.EventStore, coord.TierL1, "dram", false, entry(2, 10)))
	*now = now.Add(time.Second)
	ix.ApplySnapshotAt(pages, readAt)
	if _, ok := ix.placements(key(1)); ok {
		t.Fatal("a chunk deleted during the read must not come back")
	}
	if _, ok := ix.placements(key(3)); !ok {
		t.Fatal("a chunk stored during the read must stay")
	}
	if _, ok := ix.placements(key(2)); !ok {
		t.Fatal("a chunk of the snapshot must stay")
	}
	if got := ix.Server(s).Used[dram]; got != 17 {
		t.Fatalf("used bytes = %d, want 17", got)
	}
	if ix.Server(s).Incomplete {
		t.Fatal("the gap is older than the read: the mark must clear")
	}
	// the batches of the read are not applied to the next snapshot
	ix.ApplySnapshot([]coord.KeyPlacements{snapKey(1)})
	if _, ok := ix.placements(key(1)); !ok {
		t.Fatal("a later snapshot must not get the batches of an earlier read")
	}
}

// A read that fails keeps no batches for the next read.
func TestAbortSnapshotDropsItsBatches(t *testing.T) {
	ix, _ := newTestIndex()
	s := snapServer
	ix.ApplyBatch(batch(s, 1, 1, coord.EventStore, coord.TierL1, "dram", false, entry(1, 10)))
	ix.BeginSnapshot()
	ix.ApplyBatch(batch(s, 1, 2, coord.EventDelete, coord.TierL1, "dram", false, entry(1, 10)))
	ix.AbortSnapshot()
	if _, ok := ix.placements(key(1)); ok {
		t.Fatal("the delete must stay applied after the abort")
	}
	ix.ApplySnapshot([]coord.KeyPlacements{snapKey(1)})
	if _, ok := ix.placements(key(1)); !ok {
		t.Fatal("a snapshot after an abort must not get the batches of the failed read")
	}
}

// When the read has more batches than the index keeps, no server is complete.
func TestSnapshotOverflowMarksIncomplete(t *testing.T) {
	ix, _ := newTestIndex()
	s := snapServer
	readAt := ix.BeginSnapshot()
	for i := int64(1); i <= maxPendingBatches+1; i++ {
		ix.ApplyBatch(batch(s, 1, i, coord.EventStore, coord.TierL1, "dram", false, entry(1, 10)))
	}
	ix.ApplySnapshotAt(nil, readAt)
	if !ix.Server(s).Incomplete {
		t.Fatal("an overflow must mark the server incomplete")
	}
	ix.ApplySnapshot(nil)
	if ix.Server(s).Incomplete {
		t.Fatal("the next snapshot must clear the mark")
	}
}
