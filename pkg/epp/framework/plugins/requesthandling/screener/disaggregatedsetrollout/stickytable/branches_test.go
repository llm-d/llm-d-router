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
	"errors"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/local"
)

func only(revision string) func(string) bool {
	return func(r string) bool { return r == revision }
}

func TestReusingAnAdoptedDecisionKeepsTheCoordinationError(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	unavailable := errors.New("store unavailable")
	store := newBlockingStore(unavailable)
	ctx := context.Background()
	type result struct {
		rev string
		err error
	}
	results := make(chan result, 1)
	defer store.open()
	go func() {
		rev, _, err := table.Assign(ctx, store, 7, always, pick("v1"))
		results <- result{rev, err}
	}()
	<-store.entered
	// While GetOrSet runs, a publish adopts another replica's v3.
	store.setPeer(Shard{7: {Revision: "v3", AssignedAt: c.t.UnixNano(), Replica: 'b', UsedAt: c.t.UnixNano()}})
	if err := table.Publish(ctx, store); err != nil {
		t.Fatal(err)
	}
	store.open()
	r := <-results
	if r.rev != "v3" || !errors.Is(r.err, unavailable) {
		t.Fatalf("the request returned %q %v, want the adopted v3 and the GetOrSet error", r.rev, r.err)
	}
}

// setSyncer publishes with Set only.
// While block is set, Set waits for its context to end.
// It serves peer for every shard ID and calls onSnapshot, when set, with the
// shard ID each time adoption reads a peer snapshot.
type setSyncer struct {
	*local.LocalSyncer
	mu         sync.Mutex
	block      bool
	fail       map[string]error
	sent       []string
	deadline   bool
	peer       Shard
	onSnapshot func(id string)
}

func (s *setSyncer) PeerSnapshot(_ fwkdl.CrossReplicaSpec, id string) (any, uint64, bool) {
	if s.onSnapshot != nil {
		s.onSnapshot(id)
	}
	if s.peer == nil {
		return nil, 0, false
	}
	return s.peer, 1, true
}

func (s *setSyncer) Set(ctx context.Context, _ fwkdl.CrossReplicaSpec, id string) error {
	_, hasDeadline := ctx.Deadline()
	s.mu.Lock()
	block, err := s.block, s.fail[id]
	s.deadline = s.deadline || hasDeadline
	s.sent = append(s.sent, id)
	s.mu.Unlock()
	if block {
		<-ctx.Done()
		return ctx.Err()
	}
	return err
}

func TestPublishWithSetBoundsEachCallAndRetriesFailures(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		c := &clock{t: time.Unix(1000, 0)}
		table := newTable(c, 'a', 1024) // Timeout is 1s
		syncer := &setSyncer{LocalSyncer: local.NewLocalSyncer("l", "a"), block: true}
		ctx := context.Background()
		start := time.Now()
		if err := table.Publish(ctx, syncer); !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("a publish whose sends block returned %v, want context.DeadlineExceeded", err)
		}
		// The sends run at once, so they all end at the one Timeout.
		if elapsed := time.Since(start); elapsed != time.Second || !syncer.deadline {
			t.Fatalf("the publish took %s with deadline=%v, want %d concurrent sends ending at the 1s timeout", elapsed, syncer.deadline, Shards)
		}

		unavailable := errors.New("store unavailable")
		syncer.block, syncer.fail, syncer.sent = false, map[string]error{ShardID(3): unavailable}, nil
		if err := table.Publish(ctx, syncer); !errors.Is(err, unavailable) {
			t.Fatalf("a publish with a failing send returned %v", err)
		}
		if len(syncer.sent) != Shards {
			t.Fatalf("the publish after timeouts sent %d shards, want every shard again", len(syncer.sent))
		}
		syncer.fail, syncer.sent = nil, nil
		if err := table.Publish(ctx, syncer); err != nil {
			t.Fatal(err)
		}
		if len(syncer.sent) != 1 || syncer.sent[0] != ShardID(3) {
			t.Fatalf("the next publish sent %v, want only the failed shard %s", syncer.sent, ShardID(3))
		}
	})
}

func TestReadAndMarkDirtyIgnoreUnknownShardIDs(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	mustAssign(t, table, 0, always, pick("v1"))
	for _, tc := range []struct {
		name string
		id   string
		want int
	}{
		{name: "valid", id: ShardID(0), want: 1},
		{name: "not_hex", id: "zz", want: 0},
		{name: "out_of_range", id: "40", want: 0},
		{name: "empty", id: "", want: 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := len(table.Spec().Read(tc.id).(Shard)); got != tc.want {
				t.Fatalf("read(%q) has %d entries, want %d", tc.id, got, tc.want)
			}
		})
	}

	// Failures reported under unknown IDs mark nothing for the next publish.
	syncer := &recordingSyncer{LocalSyncer: local.NewLocalSyncer("l", "a"), fail: map[string]error{"zz": errors.New("x"), "40": errors.New("y")}}
	_ = table.Publish(context.Background(), syncer)
	syncer.fail = nil
	batches := len(syncer.batches)
	if err := table.Publish(context.Background(), syncer); err != nil {
		t.Fatal(err)
	}
	if len(syncer.batches) != batches {
		t.Fatalf("failures under unknown IDs led to a resend of %v", syncer.last())
	}
}

func TestAggregateIgnoresEmptyAndForeignValues(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	entry := Entry{Revision: "v1", AssignedAt: c.t.UnixNano(), Replica: 'b', UsedAt: c.t.UnixNano()}
	for _, tc := range []struct {
		name   string
		values []any
		want   int
	}{
		{name: "no_values", values: nil, want: 0},
		{name: "foreign_values", values: []any{"shard", 7, nil}, want: 0},
		{name: "foreign_and_shard", values: []any{"shard", Shard{1: entry}, Shard{2: entry}}, want: 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := len(table.Spec().Aggregate(tc.values).(Shard)); got != tc.want {
				t.Fatalf("the table's aggregate has %d entries, want %d", got, tc.want)
			}
		})
	}
}

// checkedStore is a sharedStore that reports whether it supports
// coordination.
type checkedStore struct {
	*sharedStore
	err error
}

func (s checkedStore) CheckCoordination() error { return s.err }

func TestTheCoordinationCheckerDecidesWhetherGetOrSetIsUsed(t *testing.T) {
	for _, tc := range []struct {
		name  string
		err   error
		calls int
	}{
		{name: "accepted", calls: 1},
		{name: "rejected", err: errors.New("no GetOrSet"), calls: 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := &clock{t: time.Unix(1000, 0)}
			table := newTable(c, 'a', 1024)
			store := checkedStore{sharedStore: newSharedStore(), err: tc.err}
			if _, _, err := table.Assign(context.Background(), store, 7, always, pick("v1")); err != nil {
				t.Fatal(err)
			}
			if calls := store.getOrSetCalls(); calls != tc.calls {
				t.Fatalf("%d GetOrSet calls, want %d", calls, tc.calls)
			}
		})
	}
}

func TestACoordinatedAssignmentIsReplacedOnlyWhenOld(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	for _, tc := range []struct {
		name     string
		existing Entry
		want     string
		wantGen  uint64
	}{
		{name: "older_than_idle_ttl", existing: Entry{Revision: "v1", AssignedAt: c.t.Add(-2 * time.Minute).UnixNano(), Replica: 'b'}, want: "v2", wantGen: 1},
		// Any live assignment the store holds is public, so replacing one that is
		// covered would split the replicas.
		{name: "nonzero_generation", existing: Entry{Revision: "v1", Generation: 2, AssignedAt: c.t.UnixNano(), Replica: 'b'}, want: "v1", wantGen: 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			table := newTable(c, 'a', 1024)
			store := newSharedStore()
			ctx := context.Background()
			if _, _, err := store.LocalSyncer.GetOrSet(ctx, "test:first", "7", tc.existing); err != nil {
				t.Fatal(err)
			}
			rev, reused, err := table.Assign(ctx, store, 7, always, pick("v2"))
			if err != nil || rev != tc.want || reused != (tc.want == "v1") {
				t.Fatalf("Assign = %q reused=%v %v, want %s", rev, reused, err, tc.want)
			}
			if stored, _ := table.Lookup(nil, 7); stored.Generation != tc.wantGen {
				t.Fatalf("the table stores generation %d, want %d", stored.Generation, tc.wantGen)
			}
		})
	}
}

func TestAnEmptySecondPickStoresNoRepick(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	store := newSharedStore()
	ctx := context.Background()
	// While GetOrSet runs, a publish adopts generation 5 on v3, which is not
	// covered, and the second pick finds no revision.
	store.onGetOrSet = func() {
		store.setPeer(Shard{7: {Revision: "v3", Generation: 5, AssignedAt: c.t.UnixNano(), Replica: 'b', UsedAt: c.t.UnixNano()}})
		_ = table.Publish(ctx, store)
	}
	picks := []string{"v2", ""}
	pickOnce := func() string {
		next := picks[0]
		picks = picks[1:]
		return next
	}
	rev, reused, err := table.Assign(ctx, store, 7, except("v3"), pickOnce)
	if rev != "" || reused || err != nil {
		t.Fatalf("Assign = %q reused=%v %v, want no revision", rev, reused, err)
	}
	if stored, _ := table.Lookup(nil, 7); stored.Revision != "v3" || stored.Generation != 5 {
		t.Fatalf("the table stores %+v, want the adopted v3 at generation 5", stored)
	}
}

func TestAdoptionCapacity(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	now := c.t.UnixNano()
	live := Entry{Revision: "v2", AssignedAt: now, Replica: 'b', UsedAt: now}
	publish := func(t *testing.T, table *Table, peer Shard) {
		t.Helper()
		syncer := &recordingSyncer{
			LocalSyncer: local.NewLocalSyncer("l", "a"),
			peer: func(_ fwkdl.CrossReplicaSpec, id string) any {
				if id == ShardID(0) {
					return peer
				}
				return Shard{}
			},
		}
		if err := table.Publish(context.Background(), syncer); err != nil {
			t.Fatal(err)
		}
	}

	t.Run("no_free_slot", func(t *testing.T) {
		table := newTable(c, 'a', Shards) // one entry per shard
		mustAssign(t, table, 0, always, pick("v1"))
		publish(t, table, Shard{Shards: live})
		if _, ok := table.Lookup(nil, Shards); ok {
			t.Fatal("a full shard of live entries adopted a new peer key")
		}
		if _, ok := table.Lookup(nil, 0); !ok {
			t.Fatal("adoption dropped a live local entry")
		}
	})

	t.Run("equal_use_keeps_the_smaller_key", func(t *testing.T) {
		for range 20 {
			table := newTable(c, 'a', Shards)
			publish(t, table, Shard{2 * Shards: live, Shards: live, 3 * Shards: live})
			if _, ok := table.Lookup(nil, Shards); !ok || table.Len() != 1 {
				t.Fatalf("a shard with room for one of three equally used keys kept %d entries, not key %d", table.Len(), Shards)
			}
		}
	})

}

func TestPublishReturnsEveryShardError(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	first, second := errors.New("first"), errors.New("second")
	syncer := &recordingSyncer{LocalSyncer: local.NewLocalSyncer("l", "a"), fail: map[string]error{ShardID(1): first, ShardID(2): second}}
	err := table.Publish(context.Background(), syncer)
	if !errors.Is(err, first) || !errors.Is(err, second) {
		t.Fatalf("Publish returned %v, want both shard errors", err)
	}
}

func TestLoadedStaysTrueAfterPeersLeave(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	syncer := &recordingSyncer{LocalSyncer: local.NewLocalSyncer("l", "a"), peer: fromAPeer}
	refresh := func() {
		c.advance(time.Second)
		if err := table.Publish(context.Background(), syncer); err != nil {
			t.Fatal(err)
		}
	}
	refresh()
	refresh()
	if !table.Loaded() {
		t.Fatal("not loaded after two refreshes with a peer")
	}
	syncer.peer = func(spec fwkdl.CrossReplicaSpec, _ string) any { return spec.Aggregate(nil) }
	refresh()
	if !table.Loaded() {
		t.Fatal("the table unloaded when its peers left")
	}
}

func TestNewRefreshInterval(t *testing.T) {
	for _, tc := range []struct {
		name     string
		interval time.Duration
		want     time.Duration
	}{
		{name: "explicit", interval: 500 * time.Millisecond, want: 500 * time.Millisecond},
		{name: "zero", interval: 0, want: DefaultRefreshInterval},
		{name: "negative", interval: -time.Second, want: DefaultRefreshInterval},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := &clock{t: time.Unix(1000, 0)}
			table := New(Config{StateKey: "test", Replica: 'a', IdleTTL: time.Minute, MaxSessions: 1024, Timeout: time.Second, RefreshInterval: tc.interval, Now: c.now})
			if got := table.Spec().StateTTL; got != 3*tc.want {
				t.Fatalf("StateTTL = %s, want three intervals of %s", got, tc.want)
			}
			syncer := &recordingSyncer{LocalSyncer: local.NewLocalSyncer("l", "a")}
			_ = table.Publish(context.Background(), syncer)
			c.advance(tc.want - time.Nanosecond)
			_ = table.Publish(context.Background(), syncer)
			c.advance(time.Nanosecond)
			_ = table.Publish(context.Background(), syncer)
			if len(syncer.batches) != 2 || len(syncer.last()) != Shards {
				t.Fatalf("refreshes sent %d batches, want one at the start and one after %s", len(syncer.batches), tc.want)
			}
		})
	}
}
