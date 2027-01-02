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

package stickytable

// What the table keeps when it is full.

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"
)

func TestTheTableHoldsExactlyMaxSessions(t *testing.T) {
	// 100 is not a multiple of the shards, and 1 leaves most shards none.
	for _, maxSessions := range []int{-Shards, 0, 1, 100, 256} {
		t.Run(fmt.Sprintf("max_%d", maxSessions), func(t *testing.T) {
			c := newClock()
			assigned, adopted := newTable(c.now, 1, maxSessions), newTable(c.now, 1, maxSessions)
			peer := Shard{}
			for key := range uint64(1000) {
				if _, _, err := assigned.Assign(context.Background(), nil, key, always, pick("v1")); err != nil && !errors.Is(err, ErrFull) {
					t.Fatal(err)
				}
				peer[key] = madeAt(c.t, "v1", 0, 2)
			}
			syncer := newFakeSyncer()
			syncer.setPeer(peer)
			mustPublish(t, adopted, syncer)
			if a, b, want := assigned.Len(), adopted.Len(), max(maxSessions, 0); a != want || b != want {
				t.Fatalf("of 1000 sessions %d were assigned and %d adopted, want %d", a, b, want)
			}
		})
	}
}

func TestAFullShardRejectsANewSession(t *testing.T) {
	c := newClock()
	table := newTable(c.now, 1, Shards) // one entry per shard
	store := newFakeSyncer()
	mustAssign(t, table, store, 0, always, "v1", "v1")
	c.advance(30 * time.Second)
	store.names = nil
	revision, _, err := table.Assign(context.Background(), store, Shards, always, pick("v2"))
	if revision != "v2" || !errors.Is(err, ErrFull) {
		t.Fatalf("a new session got %q %v, want its pick v2 and ErrFull", revision, err)
	}
	// The store must not keep an entry for a session no replica holds.
	if len(store.names) != 0 {
		t.Fatalf("a rejected session called GetOrSet for %q", store.names)
	}
	wantStored(t, table, 0, "v1", 0)
	// The slot is free once its session has been idle past IdleTTL.
	c.advance(30*time.Second + 1)
	mustAssign(t, table, store, Shards, always, "v2", "v2")
	if table.Len() != 1 {
		t.Fatalf("the table holds %d entries, want 1", table.Len())
	}
}

// TestAShardThatFillsUpDuringGetOrSetRejectsTheSession has another session
// take the last slot during the call.
func TestAShardThatFillsUpDuringGetOrSetRejectsTheSession(t *testing.T) {
	for _, fail := range []error{nil, errDown} {
		c := newClock()
		table := newTable(c.now, 1, Shards) // one entry per shard
		store := newFakeSyncer()
		store.during = func(context.Context) error {
			mustAssign(t, table, nil, 0, always, "v1", "v1")
			c.advance(time.Second)
			return fail
		}
		revision, _, err := table.Assign(context.Background(), store, Shards, always, pick("v2"))
		if revision != "v2" || !errors.Is(err, ErrFull) || (fail != nil && !errors.Is(err, fail)) {
			t.Fatalf("got %q %v, want the pick v2 with ErrFull and %v", revision, err, fail)
		}
		wantStored(t, table, 0, "v1", 0)
		wantNotStored(t, table, Shards)
	}
}

// TestASessionAPeerAssignedTakesTheLeastRecentlyUsedSlot has a full shard
// get requests for a session that a peer holds on v2.
func TestASessionAPeerAssignedTakesTheLeastRecentlyUsedSlot(t *testing.T) {
	for _, tc := range []struct {
		name       string
		covered    func(string) bool
		want       string
		generation uint64
	}{
		{name: "used", covered: always, want: "v2"},
		{name: "repicked", covered: except("v2"), want: "v3", generation: 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := newClock()
			table := newTable(c.now, 1, 2*Shards) // two entries per shard
			mustAssign(t, table, nil, Shards, always, "v1", "v1")
			c.advance(time.Second)
			mustAssign(t, table, nil, 0, always, "v1", "v1")
			c.advance(time.Second)
			syncer := newFakeSyncer()
			syncer.setPeer(Shard{2 * Shards: madeAt(c.t, "v2", 0, 2)})
			mustAssign(t, table, syncer, 2*Shards, tc.covered, "v3", tc.want)
			wantNotStored(t, table, Shards)
			wantStored(t, table, 0, "v1", 0)
			// Its uses are recorded here, so it outlives the peer's copy.
			syncer.setPeer(nil)
			for range 3 {
				c.advance(50 * time.Second)
				mustAssign(t, table, syncer, 2*Shards, always, "v4", tc.want)
			}
			wantStored(t, table, 2*Shards, tc.want, tc.generation)
		})
	}
}

// TestASessionAPeerAssignedIsServedWhenItGetsNoSlot has a shard with no slot,
// and one whose entry was used at the same time.
func TestASessionAPeerAssignedIsServedWhenItGetsNoSlot(t *testing.T) {
	for _, maxSessions := range []int{0, Shards} {
		c := newClock()
		table := newTable(c.now, 1, maxSessions)
		_, _, _ = table.Assign(context.Background(), nil, 0, always, pick("v1"))
		syncer := newFakeSyncer()
		syncer.setPeer(Shard{Shards: madeAt(c.t, "v2", 0, 2)})
		revision, reused, err := table.Assign(context.Background(), syncer, Shards, always, pick("v3"))
		if revision != "v2" || !reused || !errors.Is(err, ErrFull) {
			t.Fatalf("with %d slots the session got %q reused=%v %v, want the peer's v2 and ErrFull", maxSessions, revision, reused, err)
		}
		wantNotStored(t, table, Shards)
	}
}

func TestAdoptionFillsOnlyFreeSlots(t *testing.T) {
	c := newClock()
	recent, older := madeAt(c.t, "v2", 0, 2), madeAt(c.t.Add(-time.Second), "v2", 0, 2)
	for _, tc := range []struct {
		name string
		// localIdle is how long ago key 0 took the shard's one slot, when set.
		localIdle time.Duration
		peer      Shard
		want      uint64
	}{
		{name: "live_local_entry_stays", localIdle: time.Second, peer: Shard{Shards: recent}, want: 0},
		{name: "expired_local_entry_goes", localIdle: 2 * time.Minute, peer: Shard{Shards: recent}, want: Shards},
		{name: "most_recently_used", peer: Shard{0: older, Shards: older, 2 * Shards: recent, 3 * Shards: older}, want: 2 * Shards},
		{name: "smallest_key_of_a_tie", peer: Shard{3 * Shards: recent, Shards: recent, 2 * Shards: recent}, want: Shards},
	} {
		t.Run(tc.name, func(t *testing.T) {
			table := newTable(c.now, 1, Shards) // one entry per shard
			if tc.localIdle > 0 {
				now := c.t
				c.t = now.Add(-tc.localIdle)
				mustAssign(t, table, nil, 0, always, "v1", "v1")
				c.t = now
			}
			syncer := newFakeSyncer()
			syncer.setPeer(tc.peer)
			// A key sent under another shard's ID is not adopted.
			syncer.peers[ShardID(9)] = Shard{8: recent}
			mustPublish(t, table, syncer)
			if _, ok := lookup(table, nil, tc.want); !ok || table.Len() != 1 {
				t.Fatalf("key %d is held=%v among %d entries, want it alone", tc.want, ok, table.Len())
			}
		})
	}
}

// TestSessionsCountsTheSessionsInUse checks the count that maxSessions is
// sized from.
func TestSessionsCountsTheSessionsInUse(t *testing.T) {
	c := newClock()
	table := newTable(c.now, 1, 1024)
	mustAssign(t, table, nil, 1, always, "v1", "v1")
	mustAssign(t, table, nil, 2, always, "v1", "v1")
	syncer := newFakeSyncer()
	syncer.setPeer(Shard{2: madeAt(c.t, "v1", 0, 2), 3: madeAt(c.t, "v1", 0, 2)})
	mustPublish(t, table, syncer)
	if got := table.Sessions(); got != 3 {
		t.Fatalf("%d sessions, want the 2 assigned here and the one only a peer had", got)
	}
	// Both idle sessions still have an entry, which a new session would take.
	c.advance(time.Minute)
	mustAssign(t, table, nil, 1, always, "v2", "v1")
	c.advance(1)
	if got := table.Sessions(); got != 1 || table.Len() != 3 {
		t.Fatalf("%d sessions with %d entries, want 1 session in use and 3 entries", got, table.Len())
	}
}
