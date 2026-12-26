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
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/local"
)

func TestAnExpiredKeyInAFullShardGetsItsSlotBack(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', Shards) // one entry per shard
	store := newSharedStore()
	ctx := context.Background()
	mustAssign(t, table, 0, always, pick("v1"))
	c.advance(2 * time.Minute) // past the idle TTL
	// The expired entry fills the shard, and it is swept to make room.
	rev, reused, err := table.Assign(ctx, store, 0, always, pick("v2"))
	if rev != "v2" || reused || err != nil || store.getOrSetCalls() != 1 {
		t.Fatalf("the returning key got %q reused=%v %v after %d GetOrSet calls, want a coordinated v2",
			rev, reused, err, store.getOrSetCalls())
	}
	c.advance(2 * time.Minute)
	if rev, _, err := table.Assign(ctx, nil, 0, always, pick("v3")); rev != "v3" || err != nil {
		t.Fatalf("the returning key got %q %v from a local assignment, want v3", rev, err)
	}
	if table.Len() != 1 {
		t.Fatalf("the shard holds %d entries, want the returning key only", table.Len())
	}
}

// callGatedStore is a sharedStore whose every GetOrSet call sends a channel
// on entered and waits until the test closes it.
// When fail is set, the call then fails with it.
type callGatedStore struct {
	*sharedStore
	entered chan chan struct{}
	fail    error
}

func newCallGatedStore(fail error) *callGatedStore {
	return &callGatedStore{sharedStore: newSharedStore(), entered: make(chan chan struct{}), fail: fail}
}

func (s *callGatedStore) GetOrSet(ctx context.Context, key fwkdl.StateKey, id string, candidate any) (any, bool, error) {
	release := make(chan struct{})
	s.entered <- release
	<-release
	if s.fail != nil {
		return nil, false, s.fail
	}
	return s.sharedStore.GetOrSet(ctx, key, id, candidate)
}

type assignResult struct {
	rev    string
	reused bool
	err    error
}

// assignAsync starts Assign and returns a channel that receives its result.
func assignAsync(table *Table, syncer fwkdl.CrossReplicaSyncer, key uint64, covered func(string) bool, pick func() string) <-chan assignResult {
	result := make(chan assignResult, 1)
	go func() {
		rev, reused, err := table.Assign(context.Background(), syncer, key, covered, pick)
		result <- assignResult{rev, reused, err}
	}()
	return result
}

func TestTwoNewKeysRacingForTheLastSlotLeaveOneFull(t *testing.T) {
	unavailable := errors.New("store unavailable")
	for _, tc := range []struct {
		name string
		fail error
	}{
		{name: "coordinated"},
		{name: "get_or_set_failed", fail: unavailable},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := &clock{t: time.Unix(1000, 0)}
			table := newTable(c, 'a', Shards) // one entry per shard
			store := newCallGatedStore(tc.fail)
			// Keys 0 and 64 share shard 0, and both pass the capacity check.
			first := assignAsync(table, store, 0, always, pick("v1"))
			releaseFirst := <-store.entered
			second := assignAsync(table, store, Shards, always, pick("v2"))
			releaseSecond := <-store.entered
			close(releaseFirst)
			if r := <-first; r.rev != "v1" || !errors.Is(r.err, tc.fail) {
				t.Fatalf("key 0 got %q %v, want v1 and %v", r.rev, r.err, tc.fail)
			}
			// Key 0 was used before the second key settles, and a new key
			// still does not evict it.
			c.advance(10 * time.Second)
			close(releaseSecond)
			r := <-second
			if r.rev != "v2" || r.reused || !errors.Is(r.err, ErrFull) || (tc.fail != nil && !errors.Is(r.err, tc.fail)) {
				t.Fatalf("key %d got %q reused=%v %v after the slot was taken, want its pick v2, ErrFull and %v",
					Shards, r.rev, r.reused, r.err, tc.fail)
			}
			if _, ok := table.Lookup(nil, Shards); ok || table.Len() != 1 {
				t.Fatalf("the table holds key %d or %d entries, want key 0 only", Shards, table.Len())
			}
		})
	}
}

func TestSameKeyFirstRequestsThatBothCoordinateSettleOnTheStoredEntry(t *testing.T) {
	unavailable := errors.New("store unavailable")
	for _, tc := range []struct {
		name       string
		covered    func(string) bool
		secondPick string
		secondGot  string
		stored     Entry
	}{
		// The second request reuses the first one's entry, although its own
		// pick would win the merge.
		{name: "covered", covered: always, secondPick: "v0", secondGot: "v1", stored: Entry{Revision: "v1"}},
		// The second request does not cover v1 and picks again above it.
		{name: "not_covered", covered: only("v2"), secondPick: "v2", secondGot: "v2", stored: Entry{Revision: "v2", Generation: 1}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := &clock{t: time.Unix(1000, 0)}
			table := newTable(c, 'a', 1024)
			// Both calls fail, so each request settles its own local pick.
			store := newCallGatedStore(unavailable)
			first := assignAsync(table, store, 7, always, pick("v1"))
			releaseFirst := <-store.entered
			second := assignAsync(table, store, 7, tc.covered, pick(tc.secondPick))
			releaseSecond := <-store.entered
			close(releaseFirst)
			if r := <-first; r.rev != "v1" || !errors.Is(r.err, unavailable) {
				t.Fatalf("the first request got %q %v, want v1 and the GetOrSet error", r.rev, r.err)
			}
			close(releaseSecond)
			if r := <-second; r.rev != tc.secondGot || !errors.Is(r.err, unavailable) {
				t.Fatalf("the second request got %q %v, want %s and the GetOrSet error", r.rev, r.err, tc.secondGot)
			}
			if entry, _ := table.Lookup(nil, 7); entry.Revision != tc.stored.Revision || entry.Generation != tc.stored.Generation {
				t.Fatalf("the table stores %+v, want %s at generation %d", entry, tc.stored.Revision, tc.stored.Generation)
			}
		})
	}
}

func TestAnEmptySecondPickKeepsTheCoordinationError(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	unavailable := errors.New("store unavailable")
	store := newCallGatedStore(unavailable)
	first := assignAsync(table, store, 7, always, pick("v1"))
	releaseFirst := <-store.entered
	// The second request covers only v2, and nothing is left to pick once v1
	// wins the merge.
	picks := []string{"v2", ""}
	next := func() string {
		p := picks[0]
		picks = picks[1:]
		return p
	}
	second := assignAsync(table, store, 7, only("v2"), next)
	releaseSecond := <-store.entered
	close(releaseFirst)
	<-first
	close(releaseSecond)
	if r := <-second; r.rev != "" || r.reused || !errors.Is(r.err, unavailable) {
		t.Fatalf("an empty second pick returned %q reused=%v %v, want nothing and the GetOrSet error", r.rev, r.reused, r.err)
	}
}

// TestACoveredPeerAssignmentThatDoesNotFitIsServedWithErrFull checks that a key with a
// peer's assignment does not evict an entry used at the same instant.
func TestACoveredPeerAssignmentThatDoesNotFitIsServedWithErrFull(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', Shards) // one entry per shard
	mustAssign(t, table, 0, always, pick("v1"))
	before := table.Spec().Read(ShardID(0)).(Shard)
	now := c.t.UnixNano()
	syncer := peerSyncer{
		LocalSyncer: local.NewLocalSyncer("l", "a"),
		peer:        Shard{Shards: {Revision: "v2", AssignedAt: now, Replica: 'b', UsedAt: now}},
	}
	rev, reused, err := table.Assign(context.Background(), syncer, Shards, always, pick("v3"))
	if rev != "v2" || !reused || !errors.Is(err, ErrFull) {
		t.Fatalf("key %d got %q reused=%v %v, want the peer's v2 reused and ErrFull", Shards, rev, reused, err)
	}
	if after := table.Spec().Read(ShardID(0)).(Shard); len(after) != 1 || after[0] != before[0] {
		t.Fatalf("shard 00 changed from %+v to %+v, want key 0 only and untouched", before, after)
	}
}

// TestAnUncoveredPeerAssignmentWhoseRepickDoesNotFitIsServedWithErrFull checks that a key with a
// peer's assignment does not evict an entry used at the same instant.
func TestAnUncoveredPeerAssignmentWhoseRepickDoesNotFitIsServedWithErrFull(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', Shards) // one entry per shard
	mustAssign(t, table, 0, always, pick("v1"))
	before := table.Spec().Read(ShardID(0)).(Shard)
	now := c.t.UnixNano()
	store := &peerStore{sharedStore: newSharedStore(), peer: Shard{Shards: {Revision: "v2", AssignedAt: now, Replica: 'b', UsedAt: now}}}
	rev, reused, err := table.Assign(context.Background(), store, Shards, except("v2"), pick("v3"))
	if rev != "v3" || reused || !errors.Is(err, ErrFull) {
		t.Fatalf("key %d got %q reused=%v %v, want its re-pick v3 and ErrFull", Shards, rev, reused, err)
	}
	if after := table.Spec().Read(ShardID(0)).(Shard); len(after) != 1 || after[0] != before[0] {
		t.Fatalf("shard 00 changed from %+v to %+v, want key 0 only and untouched", before, after)
	}
	// The re-pick is coordinated once before the shard turns out full.
	if calls := store.getOrSetCalls(); calls != 1 {
		t.Fatalf("a re-pick of a peer's assignment made %d GetOrSet calls, want one", calls)
	}
}

// peerStore is a sharedStore that serves a fixed peer shard for every shard ID.
type peerStore struct {
	*sharedStore
	peer Shard
}

func (s *peerStore) PeerSnapshot(fwkdl.CrossReplicaSpec, string) (any, uint64, bool) {
	return s.peer, 1, true
}

func TestASettlementWaitsForAnotherSettlementOfTheShard(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	// Every call fails, so each request settles its own local pick.
	store := newCallGatedStore(errors.New("store unavailable"))
	inSecondPick, releasePick := make(chan struct{}), make(chan struct{})
	picks := 0
	pickInA := func() string {
		picks++
		if picks == 2 {
			close(inSecondPick)
			<-releasePick
		}
		return "v2"
	}
	// a covers only v2, b stores v1 first, and c covers anything.
	a := assignAsync(table, store, 7, only("v2"), pickInA)
	releaseA := <-store.entered
	b := assignAsync(table, store, 7, always, pick("v1"))
	releaseB := <-store.entered
	cResult := assignAsync(table, store, 7, always, pick("v0"))
	releaseC := <-store.entered
	close(releaseB)
	if r := <-b; r.rev != "v1" {
		t.Fatalf("b got %q, want v1", r.rev)
	}
	// a finds v1 uncovered and holds the shard while it picks again.
	close(releaseA)
	<-inSecondPick
	var cGot assignResult
	cDone := make(chan struct{})
	go func() {
		cGot = <-cResult
		close(cDone)
	}()
	close(releaseC)
	waitForLockWaiters(t, "stickytable.(*Table).Assign(", 1, cDone)
	close(releasePick)
	if r := <-a; r.rev != "v2" {
		t.Fatalf("a got %q, want its re-pick v2", r.rev)
	}
	<-cDone
	if cGot.rev != "v2" {
		t.Fatalf("c got %q after waiting for a's settlement, want a's re-pick v2", cGot.rev)
	}
	if entry, _ := table.Lookup(nil, 7); entry.Revision != "v2" || entry.Generation != 1 {
		t.Fatalf("the table stores %+v, want v2 at generation 1", entry)
	}
}

func TestARequestWhoseContextEndsWhileItWaitsToDecideStoresNothing(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		table := newTable(&clock{t: time.Unix(1000, 0)}, 'a', 1024)
		ctx, cancel := context.WithCancel(context.Background())
		waiting, g, holder := decideBehindAHeldShard(ctx, table)
		synctest.Wait()
		cancel()
		r := <-waiting
		close(g.release)
		<-holder
		if r.rev != "v2" || r.reused || !errors.Is(r.err, context.Canceled) {
			t.Fatalf("the cancelled request got %q reused=%v %v, want its pick v2 and context.Canceled", r.rev, r.reused, r.err)
		}
		if entry, ok := table.Lookup(nil, Shards+7); ok {
			t.Fatalf("the cancelled request stored %+v", entry)
		}
	})
}

func TestARequestWhoseContextEndsWhileItWaitsToSettleStoresNothing(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		table := newTable(&clock{t: time.Unix(1000, 0)}, 'a', 1024)
		ctx, cancel := context.WithCancel(context.Background())
		waiting, g, holder := settleBehindAHeldShard(ctx, table, newCallGatedStore(nil))
		synctest.Wait()
		cancel()
		r := <-waiting
		close(g.release)
		<-holder
		if r.rev != "v2" || r.reused || !errors.Is(r.err, context.Canceled) {
			t.Fatalf("the cancelled request got %q reused=%v %v, want its pick v2 and context.Canceled", r.rev, r.reused, r.err)
		}
		if entry, ok := table.Lookup(nil, Shards+7); ok {
			t.Fatalf("the cancelled request stored %+v", entry)
		}
	})
}

func TestARequestWhoseContextHasEndedStillTakesAFreeShard(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	// A lock that chose at random between a free shard and the ended context
	// would fail some of these.
	for range 20 {
		table := newTable(&clock{t: time.Unix(1000, 0)}, 'a', 1024)
		if rev, _, err := table.Assign(ctx, nil, 7, always, pick("v1")); rev != "v1" || err != nil {
			t.Fatalf("a request with an ended context got %q %v for a free shard, want v1 stored", rev, err)
		}
	}
}

func TestARequestWhoseGetOrSetFailedAndWhoseContextEndsWhileItWaitsToSettleKeepsBothErrors(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		table := newTable(&clock{t: time.Unix(1000, 0)}, 'a', 1024)
		unavailable := errors.New("store unavailable")
		store := newCallGatedStore(unavailable)
		ctx, cancel := context.WithCancel(context.Background())
		waiting, g, holder := settleBehindAHeldShard(ctx, table, store)
		synctest.Wait()
		cancel()
		r := <-waiting
		close(g.release)
		<-holder
		if r.rev != "v2" || r.reused || !errors.Is(r.err, context.Canceled) || !errors.Is(r.err, unavailable) {
			t.Fatalf("the cancelled request got %q reused=%v %v, want its pick v2 with context.Canceled and the GetOrSet error", r.rev, r.reused, r.err)
		}
		if entry, ok := table.Lookup(nil, Shards+7); ok {
			t.Fatalf("the cancelled request stored %+v", entry)
		}
	})
}

// holdShard07 starts a decision on key 7 that holds shard 07 until the
// returned gate is released.
func holdShard07(table *Table) (*gate, <-chan assignResult) {
	g := newGate()
	holder := assignAsync(table, nil, 7, always, g.pick("v1"))
	<-g.entered
	return g, holder
}

// settleBehindAHeldShard starts a coordinated request for key Shards+7 and,
// once it is inside GetOrSet, a decision that holds shard 07.
// The request then waits for the shard's lock only to settle.
func settleBehindAHeldShard(ctx context.Context, table *Table, store *callGatedStore) (<-chan assignResult, *gate, <-chan assignResult) {
	waiting := make(chan assignResult, 1)
	go func() {
		rev, reused, err := table.Assign(ctx, store, Shards+7, always, pick("v2"))
		waiting <- assignResult{rev, reused, err}
	}()
	releaseCall := <-store.entered
	g, holder := holdShard07(table)
	close(releaseCall)
	return waiting, g, holder
}

// decideBehindAHeldShard starts a decision that holds shard 07, then a
// request for key Shards+7 that waits for the shard's lock to decide.
func decideBehindAHeldShard(ctx context.Context, table *Table) (<-chan assignResult, *gate, <-chan assignResult) {
	g, holder := holdShard07(table)
	waiting := make(chan assignResult, 1)
	go func() {
		rev, reused, err := table.Assign(ctx, nil, Shards+7, always, pick("v2"))
		waiting <- assignResult{rev, reused, err}
	}()
	return waiting, g, holder
}

func TestARequestThatFindsTheShardFullAfterGetOrSetRechecksCoverage(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', Shards) // one entry per shard
	store := newSharedStore()
	ctx := context.Background()
	// While key 64 coordinates its covered v1, key 0 takes the shard's only
	// slot and coverage moves to v2 alone.
	onlyV2 := false
	covered := func(revision string) bool { return !onlyV2 || revision == "v2" }
	store.onGetOrSet = func() {
		mustAssign(t, table, 0, always, pick("v1"))
		onlyV2 = true
	}
	picks := []string{"v1", "v2"}
	pickNext := func() string {
		next := picks[0]
		picks = picks[1:]
		return next
	}
	rev, reused, err := table.Assign(ctx, store, Shards, covered, pickNext)
	if rev != "v2" || reused || !errors.Is(err, ErrFull) {
		t.Fatalf("Assign = %q reused=%v %v, want a new pick of the covered v2 with ErrFull", rev, reused, err)
	}
	if entry, ok := table.Lookup(nil, Shards); ok {
		t.Fatalf("the full shard stores %+v for key 64", entry)
	}
}

func TestARequestThatFindsTheShardFullAfterAFailedGetOrSetKeepsBothErrors(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', Shards) // one entry per shard
	store := &replacementStore{sharedStore: newSharedStore()}
	ctx := context.Background()
	errDown := errors.New("store unavailable")
	onlyV2 := false
	covered := func(revision string) bool { return !onlyV2 || revision == "v2" }
	store.first = func(context.Context) (any, bool, error) {
		mustAssign(t, table, 0, always, pick("v1"))
		onlyV2 = true
		return nil, false, errDown
	}
	picks := []string{"v1", "v2"}
	pickNext := func() string {
		next := picks[0]
		picks = picks[1:]
		return next
	}
	rev, _, err := table.Assign(ctx, store, Shards, covered, pickNext)
	if rev != "v2" || !errors.Is(err, ErrFull) || !errors.Is(err, errDown) {
		t.Fatalf("Assign = %q %v, want a new pick of the covered v2 with ErrFull and the GetOrSet failure", rev, err)
	}
}

func TestARequestWhoseContextEndsWhileItWaitsToSettleRechecksCoverage(t *testing.T) {
	errDown := errors.New("store unavailable")
	for _, tc := range []struct {
		name string
		fail error
	}{
		{name: "coordinated"},
		{name: "get_or_set_failed", fail: errDown},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				table := newTable(&clock{t: time.Unix(1000, 0)}, 'a', 1024)
				store := newCallGatedStore(tc.fail)
				ctx, cancel := context.WithCancel(context.Background())
				// Coverage moves from v2 to v3 while the request coordinates its v2.
				var onlyV3 atomic.Bool
				covered := func(revision string) bool { return !onlyV3.Load() || revision == "v3" }
				picks := []string{"v2", "v3"}
				pickNext := func() string {
					next := picks[0]
					picks = picks[1:]
					return next
				}
				waiting := make(chan assignResult, 1)
				go func() {
					rev, reused, err := table.Assign(ctx, store, Shards+7, covered, pickNext)
					waiting <- assignResult{rev, reused, err}
				}()
				releaseCall := <-store.entered
				g, holder := holdShard07(table)
				onlyV3.Store(true)
				close(releaseCall)
				synctest.Wait()
				cancel()
				r := <-waiting
				close(g.release)
				<-holder
				if r.rev != "v3" || r.reused || !errors.Is(r.err, context.Canceled) || (tc.fail != nil && !errors.Is(r.err, tc.fail)) {
					t.Fatalf("the cancelled request got %q reused=%v %v, want a new pick of the covered v3 with every error", r.rev, r.reused, r.err)
				}
				if entry, ok := table.Lookup(nil, Shards+7); ok {
					t.Fatalf("the cancelled request stored %+v", entry)
				}
			})
		})
	}
}
