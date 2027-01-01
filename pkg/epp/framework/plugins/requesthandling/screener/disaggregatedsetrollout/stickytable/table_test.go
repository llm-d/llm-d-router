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

import (
	"context"
	"testing"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

func TestMergeRanksAssignments(t *testing.T) {
	base := Entry{Revision: "v2", Generation: 1, AssignedAt: 5, Replica: 2, UsedAt: 10}
	for _, tc := range []struct {
		name          string
		winner, loser Entry
	}{
		{name: "higher_generation", winner: Entry{Revision: "v3", Generation: 2, AssignedAt: 9, Replica: 3, UsedAt: 10}, loser: base},
		{name: "earlier_assignment", winner: Entry{Revision: "v3", Generation: 1, AssignedAt: 4, Replica: 3, UsedAt: 10}, loser: base},
		{name: "smaller_replica", winner: Entry{Revision: "v3", Generation: 1, AssignedAt: 5, Replica: 1, UsedAt: 10}, loser: base},
		{name: "smaller_revision", winner: Entry{Revision: "v1", Generation: 1, AssignedAt: 5, Replica: 2, UsedAt: 10}, loser: base},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// The loser's later use is kept with the winner's assignment.
			tc.loser.UsedAt = 20
			want := tc.winner
			want.UsedAt = 20
			if a, b := Merge(tc.winner, tc.loser), Merge(tc.loser, tc.winner); a != want || b != want {
				t.Fatalf("merged to %+v and %+v, want %+v in either order", a, b, want)
			}
		})
	}
}

// TestAggregateIsOrderIndependent merges five copies of one session in every
// order, each twice and inside nested aggregates, as replicas receive them.
func TestAggregateIsOrderIndependent(t *testing.T) {
	entries := []Entry{
		{Revision: "v1", AssignedAt: 10, Replica: 1, UsedAt: 50},
		{Revision: "v2", AssignedAt: 20, Replica: 2, UsedAt: 70},
		{Revision: "v2", AssignedAt: 10, Replica: 3, UsedAt: 30},
		{Revision: "v3", Generation: 1, AssignedAt: 90, Replica: 4, UsedAt: 60},
		{Revision: "v1", Generation: 1, AssignedAt: 90, Replica: 4, UsedAt: 40},
	}
	want := Entry{Revision: "v1", Generation: 1, AssignedAt: 90, Replica: 4, UsedAt: 70}
	aggregate := newTable((&clock{t: time.Unix(0, 100)}).now, 1, 1024).Spec().Aggregate
	var visit func(chosen, rest []Entry)
	visit = func(chosen, rest []Entry) {
		if len(rest) == 0 {
			values := make([]any, 0, 2*len(chosen))
			for _, e := range chosen {
				values = append(values, Shard{1: e}, aggregate([]any{Shard{1: e}}))
			}
			if got := aggregate(values).(Shard)[1]; got != want {
				t.Fatalf("order %v merged to %+v, want %+v", chosen, got, want)
			}
		}
		for i := range rest {
			others := append(append([]Entry{}, rest[:i]...), rest[i+1:]...)
			visit(append(append([]Entry{}, chosen...), rest[i]), others)
		}
	}
	visit(nil, entries)
}

func TestAggregateDropsExpiredCopies(t *testing.T) {
	c := newClock()
	table := newTable(c.now, 1, 1024)
	live := madeAt(c.t, "v2", 0, 2)
	// A copy stays 4s past IdleTTL, since a later use may be on its way.
	kept, expired := madeAt(c.t.Add(-64*time.Second), "v1", 3, 3), madeAt(c.t.Add(-64*time.Second-1), "v1", 3, 3)
	got := table.Spec().Aggregate([]any{Shard{7: expired, 8: expired, 9: kept}, Shard{7: live}}).(Shard)
	if len(got) != 2 || got[7] != live || got[9] != kept {
		t.Fatalf("the aggregate is %+v, want key 7 on the live v2 and key 9 kept", got)
	}
}

func TestAnAssignmentIsKeptWhileCoveredAndRepickedOnce(t *testing.T) {
	table := newTable(newClock().now, 1, 1024)
	if reused := mustAssign(t, table, nil, 7, always, "v1", "v1"); reused {
		t.Fatal("a first assignment was reported as reused")
	}
	if reused := mustAssign(t, table, nil, 7, always, "v2", "v1"); !reused {
		t.Fatal("a kept assignment was not reported as reused")
	}
	if reused := mustAssign(t, table, nil, 7, except("v1"), "v2", "v2"); reused {
		t.Fatal("a re-pick was reported as reused")
	}
	// The session does not go back when v1 is covered again.
	mustAssign(t, table, nil, 7, always, "v1", "v2")
	wantStored(t, table, 7, "v2", 1)
}

func TestAnAssignmentExpiresIdleTTLAfterItsLastUse(t *testing.T) {
	c := newClock()
	table := newTable(c.now, 1, 1024)
	mustAssign(t, table, nil, 7, always, "v1", "v1")
	for range 3 {
		c.advance(50 * time.Second)
		mustAssign(t, table, nil, 7, always, "v2", "v1")
	}
	// Publishing is not a use.
	c.advance(time.Minute)
	mustPublish(t, table, newFakeSyncer())
	wantStored(t, table, 7, "v1", 0)
	c.advance(1)
	wantNotStored(t, table, 7)
	// The expired v1 is still in the table, and it must not win over the new
	// assignment.
	c.advance(time.Minute)
	mustAssign(t, table, nil, 7, always, "v2", "v2")
	mustAssign(t, table, nil, 7, always, "v3", "v2")
}

func TestAdoptingAPeersAssignmentIsNotAUse(t *testing.T) {
	c := newClock()
	table := newTable(c.now, 1, 1024)
	syncer := newFakeSyncer()
	syncer.setPeer(Shard{7: madeAt(c.t, "v1", 0, 2)})
	c.advance(40 * time.Second)
	mustPublish(t, table, syncer)
	wantStored(t, table, 7, "v1", 0)
	c.advance(25 * time.Second)
	mustPublish(t, table, syncer)
	if entry, ok := lookup(table, syncer, 7); ok || table.Len() != 0 {
		t.Fatalf("a session idle for 65s is still on %+v with %d entries held", entry, table.Len())
	}
}

func TestAPeersLiveAssignmentReplacesAnExpiredLocalOne(t *testing.T) {
	c := newClock()
	table := newTable(c.now, 1, 1024)
	mustAssign(t, table, nil, 7, always, "v1", "v1")
	c.advance(2 * time.Minute)
	syncer := newFakeSyncer()
	syncer.setPeer(Shard{7: madeAt(c.t, "v2", 0, 2)})
	if entry, ok := lookup(table, syncer, 7); !ok || entry.Revision != "v2" {
		t.Fatalf("lookup = %+v %v, want the peer's v2", entry, ok)
	}
	mustPublish(t, table, syncer)
	wantStored(t, table, 7, "v2", 0)
}

// TestAUseThatHasNotReachedThePeerKeepsTheAssignment has replica 2 decide a
// session that replica 1 used within IdleTTL, before that use is published.
func TestAUseThatHasNotReachedThePeerKeepsTheAssignment(t *testing.T) {
	const margin = 4 * time.Second // two refreshes and two sends of 1s
	for _, tc := range []struct {
		name string
		// adopted has replica 2 hold replica 1's first copy and publish just
		// before it decides, which must not sweep the copy.
		// Otherwise it finds the assignment through GetOrSet.
		adopted bool
		idle    time.Duration
		want    string
	}{
		{name: "adopted_copy", adopted: true, idle: time.Minute + margin, want: "v1"},
		{name: "adopted_copy_past_the_margin", adopted: true, idle: time.Minute + margin + 1, want: "v2"},
		{name: "coordinated", idle: time.Minute + margin, want: "v1"},
		{name: "coordinated_past_the_margin", idle: time.Minute + margin + 1, want: "v2"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := newClock()
			a, b := newTable(c.now, 1, 1024), newTable(c.now, 2, 1024)
			store := newFakeSyncer()
			mustAssign(t, a, store, 7, always, "v1", "v1")
			if tc.adopted {
				store = newFakeSyncer()
				store.setPeer(a.Spec().Read(ShardID(7)).(Shard))
				mustPublish(t, b, store)
				store.setPeer(nil)
			}
			c.advance(tc.idle)
			mustPublish(t, b, store)
			mustAssign(t, b, store, 7, always, "v2", tc.want)
			// A kept assignment must not get a public replacement.
			if tc.adopted && tc.want == "v1" && len(store.names) != 0 {
				t.Fatalf("GetOrSet was called for %q", store.names)
			}
		})
	}
}

// TestAShardReadIsACopy checks what a syncer encodes while requests change
// the table.
func TestAShardReadIsACopy(t *testing.T) {
	table := newTable(newClock().now, 1, 1024)
	mustAssign(t, table, nil, 7, always, "v1", "v1")
	shard := table.Spec().Read(ShardID(7)).(Shard)
	mustAssign(t, table, nil, 7, except("v1"), "v2", "v2")
	if shard[7].Revision != "v1" {
		t.Fatalf("a shard read before a re-pick changed to %+v", shard[7])
	}
}

// keyedSyncer keeps the shards of each state key apart, as the syncers that
// share a store do.
type keyedSyncer struct {
	*fakeSyncer
	stored map[fwkdl.StateKey]map[string]Shard
}

func (s keyedSyncer) Set(_ context.Context, spec fwkdl.CrossReplicaSpec, id string) error {
	shard := spec.Read(id).(Shard)
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.stored[spec.StateKey] == nil {
		s.stored[spec.StateKey] = map[string]Shard{}
	}
	s.stored[spec.StateKey][id] = shard
	return nil
}

func (s keyedSyncer) PeerSnapshot(spec fwkdl.CrossReplicaSpec, id string) (any, uint64, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	shard, ok := s.stored[spec.StateKey][id]
	return shard, 1, ok
}

func TestTablesPublishAndReadUnderTheirOwnStateKey(t *testing.T) {
	c := newClock()
	syncer := keyedSyncer{newFakeSyncer(), map[fwkdl.StateKey]map[string]Shard{}}
	under := func(key fwkdl.StateKey, replica uint64) *Table {
		return New(Config{StateKey: key, Replica: replica, IdleTTL: time.Minute, MaxSessions: 1024, Timeout: time.Second, Now: c.now})
	}
	for i, key := range []fwkdl.StateKey{"rollout-a", "rollout-b"} {
		table, revision := under(key, uint64(i)), "of-"+string(key)
		mustAssign(t, table, nil, 7, always, revision, revision)
		mustPublish(t, table, syncer)
	}
	for _, key := range []fwkdl.StateKey{"rollout-a", "rollout-b"} {
		if entry, ok := lookup(under(key, 9), syncer, 7); !ok || entry.Revision != "of-"+string(key) {
			t.Fatalf("a table under %s read %+v %v from its peers", key, entry, ok)
		}
	}
	if _, ok := lookup(under("rollout-c", 9), syncer, 7); ok {
		t.Fatal("a table read an assignment published under another state key")
	}
}

// onePeer is a syncer that answers PeerSnapshot with one shard and without
// allocating.
type onePeer struct {
	fwkdl.CrossReplicaSyncer
	shard any
}

func (p onePeer) PeerSnapshot(fwkdl.CrossReplicaSpec, string) (any, uint64, bool) {
	return p.shard, 1, true
}

// TestReadingThePeersAllocatesNothing covers a read that every Assign makes.
func TestReadingThePeersAllocatesNothing(t *testing.T) {
	table := newTable(time.Now, 1, 1024)
	want := madeAt(time.Unix(1000, 0), "v1", 0, 2)
	var syncer fwkdl.CrossReplicaSyncer = onePeer{shard: Shard{7: want}}
	var got Entry
	if allocs := testing.AllocsPerRun(100, func() { got, _ = table.peerEntry(syncer, 7) }); allocs != 0 || got != want {
		t.Fatalf("a read of the peers' entry returned %+v with %v allocations, want %+v with none", got, allocs, want)
	}
}

func TestTheStateTTLFollowsTheRefreshInterval(t *testing.T) {
	table := New(Config{StateKey: "test", RefreshInterval: 5 * time.Second})
	if ttl := table.Spec().StateTTL; ttl != 15*time.Second {
		t.Fatalf("the state TTL is %s, want three refresh intervals of 5s", ttl)
	}
}

func TestTablesUnderDifferentStateKeysShareNoAssignment(t *testing.T) {
	store := newFakeSyncer()
	for _, revision := range []string{"v1", "v2"} {
		table := New(Config{StateKey: fwkdl.StateKey("rollout-" + revision), IdleTTL: time.Minute, MaxSessions: 1024, Timeout: time.Second})
		if got, _, err := table.Assign(context.Background(), store, 7, always, pick(revision)); got != revision || err != nil {
			t.Fatalf("a table under its own state key got %q %v, want its pick %s", got, err, revision)
		}
	}
}
