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

const (
	propagationIdleTTL = 10 * time.Second
	propagationRefresh = 250 * time.Millisecond
	propagationTimeout = 50 * time.Millisecond
	// propagationMargin is how long a use can take to reach a peer: this
	// replica's next refresh and the peer's next refresh, each with a send.
	propagationMargin = 2 * (propagationRefresh + propagationTimeout)
)

func newPropagationTable(c *clock, replica uint64) *Table {
	return New(Config{
		StateKey:        "test",
		Replica:         replica,
		IdleTTL:         propagationIdleTTL,
		MaxSessions:     1024,
		Timeout:         propagationTimeout,
		RefreshInterval: propagationRefresh,
		Now:             c.now,
	})
}

// exchange gives each table the other's shard of key, as a publish would.
func exchange(t *testing.T, store *sharedStore, key uint64, from, to *Table) {
	t.Helper()
	store.setPeer(from.Spec().Read(ShardID(key)).(Shard))
	if err := to.Publish(context.Background(), store); err != nil {
		t.Fatal(err)
	}
}

func TestAPeerKeepsAnAssignmentWhoseUseHasNotReachedItYet(t *testing.T) {
	for _, tc := range []struct {
		name string
		// coordinated assigns v1 through GetOrSet, and peer gives b a's copy.
		coordinated, peer bool
		// touch is when a uses the session again without publishing it.
		touch time.Duration
		at    time.Duration
		want  Entry
	}{
		// a's use at 9.9s has not reached b when b gets the session at 10.1s.
		{name: "peer_copy", peer: true, touch: 9900 * time.Millisecond, at: 10100 * time.Millisecond, want: Entry{Revision: "v1", Replica: 'a'}},
		{name: "coordinated_entry_only", coordinated: true, touch: 9900 * time.Millisecond, at: 10100 * time.Millisecond, want: Entry{Revision: "v1", Replica: 'a'}},
		{name: "peer_copy_at_the_margin", peer: true, at: propagationIdleTTL + propagationMargin, want: Entry{Revision: "v1", Replica: 'a'}},
		{name: "coordinated_entry_at_the_margin", coordinated: true, at: propagationIdleTTL + propagationMargin, want: Entry{Revision: "v1", Replica: 'a'}},
		{name: "peer_copy_past_the_margin", peer: true, at: propagationIdleTTL + propagationMargin + time.Millisecond, want: Entry{Revision: "v2", Replica: 'b'}},
		{name: "coordinated_entry_past_the_margin", coordinated: true, at: propagationIdleTTL + propagationMargin + time.Millisecond, want: Entry{Revision: "v2", Generation: 1, Replica: 'b'}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := &clock{t: time.Unix(1000, 0)}
			start := c.t
			store := newSharedStore()
			a, b := newPropagationTable(c, 'a'), newPropagationTable(c, 'b')
			ctx := context.Background()
			var syncer fwkdl.CrossReplicaSyncer
			if tc.coordinated {
				syncer = store
			}
			if rev, _, err := a.Assign(ctx, syncer, 7, always, pick("v1")); rev != "v1" || err != nil {
				t.Fatalf("a assigned %q %v", rev, err)
			}
			if tc.peer {
				store.setPeer(a.Spec().Read(ShardID(7)).(Shard))
			}
			if tc.touch > 0 {
				c.t = start.Add(tc.touch)
				if rev, reused, err := a.Assign(ctx, nil, 7, always, pick("v3")); rev != "v1" || !reused || err != nil {
					t.Fatalf("a's use returned %q reused=%v %v", rev, reused, err)
				}
			}
			c.t = start.Add(tc.at)
			rev, reused, err := b.Assign(ctx, store, 7, always, pick("v2"))
			if err != nil || rev != tc.want.Revision || reused != (tc.want.Replica == 'a') {
				t.Fatalf("b returned %q reused=%v %v, want %+v", rev, reused, err, tc.want)
			}
			got, _ := b.Lookup(nil, 7)
			if got.Revision != tc.want.Revision || got.Generation != tc.want.Generation || got.Replica != tc.want.Replica {
				t.Fatalf("b stores %+v, want %+v", got, tc.want)
			}
			if tc.want.Replica != 'a' {
				return
			}
			// Once both uses are published, both replicas hold a's assignment.
			exchange(t, store, 7, a, b)
			exchange(t, store, 7, b, a)
			for name, table := range map[string]*Table{"a": a, "b": b} {
				if got, ok := table.Lookup(nil, 7); !ok || got.Revision != "v1" || got.Generation != 0 || got.Replica != 'a' {
					t.Fatalf("%s holds %+v %v after the exchange, want a's v1 at generation 0", name, got, ok)
				}
			}
		})
	}
}

func TestACopyAdoptedDuringGetOrSetIsKeptWithinTheMargin(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	store := newSharedStore()
	table := newPropagationTable(c, 'b')
	ctx := context.Background()
	// A publish during GetOrSet adopts v3, last used 9s before, and 1.1s pass,
	// so the copy is past the idle TTL but within the margin when b settles.
	store.onGetOrSet = func() {
		used := c.t.Add(-9 * time.Second).UnixNano()
		store.setPeer(Shard{7: {Revision: "v3", AssignedAt: used, Replica: 'c', UsedAt: used}})
		if err := table.Publish(ctx, store); err != nil {
			t.Error(err)
		}
		c.advance(1100 * time.Millisecond)
	}
	rev, reused, err := table.Assign(ctx, store, 7, always, pick("v1"))
	if rev != "v3" || !reused || err != nil {
		t.Fatalf("Assign = %q reused=%v %v, want the adopted v3", rev, reused, err)
	}
}

func TestTheMarginHoldsInThePeerAggregateButNotInLookupOrCapacity(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := New(Config{StateKey: "test", Replica: 'a', IdleTTL: propagationIdleTTL, MaxSessions: Shards, Timeout: propagationTimeout, RefreshInterval: propagationRefresh, Now: c.now})
	idleFor := func(d time.Duration) Entry {
		used := c.t.Add(-d).UnixNano()
		return Entry{Revision: "v1", AssignedAt: used, Replica: 'b', UsedAt: used}
	}
	// The peer aggregate keeps a copy within the margin and drops one past it.
	within, past := idleFor(propagationIdleTTL+propagationMargin), idleFor(propagationIdleTTL+propagationMargin+time.Millisecond)
	aggregate := table.Spec().Aggregate([]any{Shard{7: within, 8: past}}).(Shard)
	if _, ok := aggregate[7]; !ok || len(aggregate) != 1 {
		t.Fatalf("the peer aggregate is %+v, want only the copy within the margin", aggregate)
	}
	// Lookup does not return a copy past the idle TTL.
	idle := idleFor(propagationIdleTTL + time.Millisecond)
	syncer := peerSyncer{LocalSyncer: newSharedStore().LocalSyncer, peer: Shard{7: idle}}
	if got, ok := table.Lookup(syncer, 7); ok {
		t.Fatalf("Lookup returned %+v, want the copy expired at the idle TTL", got)
	}
	// A full shard gives the slot of an entry past the idle TTL to a new key.
	if err := table.Publish(context.Background(), syncer); err != nil {
		t.Fatal(err)
	}
	if rev, _, err := table.Assign(context.Background(), nil, Shards+7, always, pick("v2")); rev != "v2" || err != nil {
		t.Fatalf("a new key in the full shard got %q %v, want the idle entry's slot", rev, err)
	}
}

// cachingStore is a sharedStore whose peer snapshot is the table's aggregate
// of the peer shard, computed when the table sends, as redis-syncer caches
// it.
type cachingStore struct {
	*sharedStore
	cached Shard
}

func (s *cachingStore) SetBatch(_ context.Context, spec fwkdl.CrossReplicaSpec, _ []string, _ time.Duration) map[string]error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.cached = spec.Aggregate([]any{s.peer}).(Shard)
	return nil
}

func (s *cachingStore) PeerSnapshot(fwkdl.CrossReplicaSpec, string) (any, uint64, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.cached, 1, s.cached != nil
}

func TestAPublishWithinTheMarginKeepsAnAssignmentInUse(t *testing.T) {
	for _, tc := range []struct {
		name string
		// adopted gives b a's v1 at the start.
		adopted bool
		// peer keeps a's first copy in the store for b's later publish.
		peer bool
		// coordinated lets b's decision read the store's snapshot.
		coordinated bool
	}{
		// a's touch at 9.9s has not reached b when b publishes at 10.05s and
		// gets the session at 10.1s.
		{name: "cached_snapshot", peer: true, coordinated: true},
		{name: "adopted_copy", adopted: true},
		{name: "copy_adopted_at_the_publish", peer: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := &clock{t: time.Unix(1000, 0)}
			start := c.t
			a, b := newPropagationTable(c, 'a'), newPropagationTable(c, 'b')
			store := &cachingStore{sharedStore: newSharedStore()}
			ctx := context.Background()
			if rev, _, err := a.Assign(ctx, nil, 7, always, pick("v1")); rev != "v1" || err != nil {
				t.Fatalf("a assigned %q %v", rev, err)
			}
			first := a.Spec().Read(ShardID(7)).(Shard)
			if tc.adopted {
				store.setPeer(first)
				if err := b.Publish(ctx, store); err != nil {
					t.Fatal(err)
				}
			}
			store.setPeer(nil)
			if tc.peer {
				store.setPeer(first)
			}
			c.t = start.Add(9900 * time.Millisecond)
			if rev, reused, err := a.Assign(ctx, nil, 7, always, pick("v3")); rev != "v1" || !reused || err != nil {
				t.Fatalf("a's use returned %q reused=%v %v", rev, reused, err)
			}
			c.t = start.Add(10050 * time.Millisecond)
			if err := b.Publish(ctx, store); err != nil {
				t.Fatal(err)
			}
			c.t = start.Add(10100 * time.Millisecond)
			var syncer fwkdl.CrossReplicaSyncer
			if tc.coordinated {
				syncer = store
			}
			rev, reused, err := b.Assign(ctx, syncer, 7, always, pick("v2"))
			if rev != "v1" || !reused || err != nil {
				t.Fatalf("b returned %q reused=%v %v, want a's v1 kept", rev, reused, err)
			}
		})
	}
}

func TestAFirstAssignmentDoesNotReplaceAHigherGenerationWithinTheMargin(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	store := newSharedStore()
	table := newPropagationTable(c, 'b')
	ctx := context.Background()
	// A publish during GetOrSet adopts generation 5 on v3, which is not
	// covered, and the copy then ages past the idle TTL but stays within the
	// margin.
	store.onGetOrSet = func() {
		used := c.t.Add(-9 * time.Second).UnixNano()
		store.setPeer(Shard{7: {Revision: "v3", Generation: 5, AssignedAt: used, Replica: 'c', UsedAt: used}})
		if err := table.Publish(ctx, store); err != nil {
			t.Error(err)
		}
		c.advance(1100 * time.Millisecond)
	}
	picks := []string{"v1", "v2"}
	pickNext := func() string {
		next := picks[0]
		picks = picks[1:]
		return next
	}
	rev, _, err := table.Assign(ctx, store, 7, except("v3"), pickNext)
	if rev != "v2" || err != nil {
		t.Fatalf("Assign = %q %v, want a re-pick above the adopted generation", rev, err)
	}
	// A peer still holds generation 5, so a lower generation would revert to
	// it on the next merge.
	if entry := table.Spec().Read(ShardID(7)).(Shard)[7]; entry.Revision != "v2" || entry.Generation != 6 {
		t.Fatalf("the table stores %+v, want v2 at generation 6", entry)
	}
}
