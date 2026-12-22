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
	"fmt"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/local"
)

func TestAnEmptyFirstPickStoresNothing(t *testing.T) {
	table := newTable(&clock{t: time.Unix(1000, 0)}, 'a', 1024)
	rev, reused, err := table.Assign(context.Background(), nil, 7, always, pick(""))
	if rev != "" || reused || err != nil || table.Len() != 0 {
		t.Fatalf("an empty pick returned %q reused=%v %v and stored %d entries, want nothing", rev, reused, err, table.Len())
	}
	assertTheShardIsFree(t, table, Shards+7)
}

// assertTheShardIsFree checks that a decision on key, bounded by a second,
// gets its shard's lock and stores its pick.
func assertTheShardIsFree(t *testing.T, table *Table, key uint64) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	if rev, _, err := table.Assign(ctx, nil, key, always, pick("v1")); rev != "v1" || err != nil {
		t.Fatalf("the next decision on shard %s returned %q %v, want v1 stored", ShardID(key), rev, err)
	}
}

func TestAnEmptyFirstPickIsNotCoordinated(t *testing.T) {
	table := newTable(&clock{t: time.Unix(1000, 0)}, 'a', 1024)
	store := newSharedStore()
	rev, reused, err := table.Assign(context.Background(), store, 7, always, pick(""))
	if rev != "" || reused || err != nil {
		t.Fatalf("an empty pick returned %q reused=%v %v, want nothing", rev, reused, err)
	}
	if table.Len() != 0 || store.getOrSetCalls() != 0 {
		t.Fatalf("an empty pick stored %d entries and made %d GetOrSet calls, want none", table.Len(), store.getOrSetCalls())
	}
	assertTheShardIsFree(t, table, Shards+7)
}

// foreignStore answers GetOrSet with a value that is not an Entry.
type foreignStore struct{ *sharedStore }

func (foreignStore) GetOrSet(context.Context, fwkdl.StateKey, string, any) (any, bool, error) {
	return "v9", true, nil
}

func TestAGetOrSetResultOfAnotherTypeKeepsTheLocalPick(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	rev, reused, err := table.Assign(context.Background(), foreignStore{newSharedStore()}, 7, always, pick("v1"))
	if rev != "v1" || reused || err == nil || !strings.Contains(err.Error(), "unexpected value string") {
		t.Fatalf("a GetOrSet result of another type returned %q reused=%v %v, want the local v1 and the error", rev, reused, err)
	}
	if entry, _ := table.Lookup(nil, 7); entry.Revision != "v1" || entry.Generation != 0 {
		t.Fatalf("the table stores %+v, want the local v1 at generation 0", entry)
	}
}

// ctxStore is a sharedStore whose GetOrSet records its context's deadline and
// waits for the context to end.
// It gives up after an hour, so a call without a deadline fails the test
// instead of hanging it.
type ctxStore struct {
	*sharedStore
	deadline time.Time
}

func (s *ctxStore) GetOrSet(ctx context.Context, _ fwkdl.StateKey, _ string, _ any) (any, bool, error) {
	s.deadline, _ = ctx.Deadline()
	select {
	case <-ctx.Done():
		return nil, false, ctx.Err()
	case <-time.After(time.Hour):
		return nil, false, errors.New("the context never ended")
	}
}

func TestGetOrSetEndsAtTheTimeoutOrTheCallersCancellation(t *testing.T) {
	for _, tc := range []struct {
		name     string
		cancelAt time.Duration
		elapsed  time.Duration
		want     error
	}{
		// An hour is past the end of the test, so the Timeout ends the call.
		{name: "timeout", cancelAt: time.Hour, elapsed: time.Second, want: context.DeadlineExceeded},
		{name: "cancel", cancelAt: 100 * time.Millisecond, elapsed: 100 * time.Millisecond, want: context.Canceled},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				c := &clock{t: time.Unix(1000, 0)}
				table := newTable(c, 'a', 1024) // Timeout is 1s
				store := &ctxStore{sharedStore: newSharedStore()}
				ctx, cancel := context.WithCancel(context.Background())
				defer cancel()
				defer time.AfterFunc(tc.cancelAt, cancel).Stop()
				start := time.Now()
				rev, _, err := table.Assign(ctx, store, 7, always, pick("v1"))
				if elapsed := time.Since(start); elapsed != tc.elapsed || rev != "v1" || !errors.Is(err, tc.want) {
					t.Fatalf("GetOrSet ended after %s with %q %v, want %s, the local v1 and %v", elapsed, rev, err, tc.elapsed, tc.want)
				}
				if want := start.Add(time.Second); !store.deadline.Equal(want) {
					t.Fatalf("GetOrSet got the deadline %v, want the 1s timeout %v", store.deadline, want)
				}
			})
		})
	}
}

func TestACloneIsIndependentOfItsShard(t *testing.T) {
	original := Shard{1: {Revision: "v1"}}
	clone := original.Clone().(Shard)
	clone[1] = Entry{Revision: "v2"}
	clone[2] = Entry{Revision: "v3"}
	if len(original) != 1 || original[1].Revision != "v1" {
		t.Fatalf("changing the clone changed the shard to %+v", original)
	}
}

// hookedSyncer runs during inside every SetBatch, while the send is in
// progress.
type hookedSyncer struct {
	*recordingSyncer
	during func()
}

func (s *hookedSyncer) SetBatch(ctx context.Context, spec fwkdl.CrossReplicaSpec, ids []string, timeout time.Duration) map[string]error {
	if s.during != nil {
		s.during()
	}
	return s.recordingSyncer.SetBatch(ctx, spec, ids, timeout)
}

func TestAChangeDuringASendIsSentByTheNextPublish(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	ctx := context.Background()
	syncer := &hookedSyncer{recordingSyncer: &recordingSyncer{LocalSyncer: local.NewLocalSyncer("l", "a")}}
	syncer.during = func() {
		syncer.during = nil
		mustAssign(t, table, 9, always, pick("v1"))
	}
	if err := table.Publish(ctx, syncer); err != nil {
		t.Fatal(err)
	}
	c.advance(250 * time.Millisecond)
	if err := table.Publish(ctx, syncer); err != nil {
		t.Fatal(err)
	}
	if got := syncer.last(); len(syncer.batches) != 2 || len(got) != 1 || got[0] != ShardID(9) {
		t.Fatalf("after a change during the first send the next publish sent %v, want %s", got, ShardID(9))
	}
}

// timeoutSyncer records the timeout of every SetBatch.
type timeoutSyncer struct {
	*recordingSyncer
	timeouts []time.Duration
}

func (s *timeoutSyncer) SetBatch(ctx context.Context, spec fwkdl.CrossReplicaSpec, ids []string, timeout time.Duration) map[string]error {
	s.timeouts = append(s.timeouts, timeout)
	return s.recordingSyncer.SetBatch(ctx, spec, ids, timeout)
}

func TestPublishPassesTheTimeoutToSetBatch(t *testing.T) {
	table := New(Config{StateKey: "test", Replica: 'a', IdleTTL: time.Minute, MaxSessions: 1024, Timeout: 3 * time.Second})
	syncer := &timeoutSyncer{recordingSyncer: &recordingSyncer{LocalSyncer: local.NewLocalSyncer("l", "a")}}
	if err := table.Publish(context.Background(), syncer); err != nil {
		t.Fatal(err)
	}
	if len(syncer.timeouts) != 1 || syncer.timeouts[0] != 3*time.Second {
		t.Fatalf("SetBatch got the timeouts %v, want the configured 3s", syncer.timeouts)
	}
}

func TestAPeerSnapshotOfAnotherTypeIsIgnored(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	ctx := context.Background()
	syncer := &recordingSyncer{
		LocalSyncer: local.NewLocalSyncer("l", "a"),
		peer:        func(fwkdl.CrossReplicaSpec, string) any { return map[uint64]Entry{7: {Revision: "v9"}} },
	}
	if entry, ok := table.Lookup(syncer, 7); ok {
		t.Fatalf("Lookup read %+v from a snapshot of another type", entry)
	}
	if rev, _, err := table.Assign(ctx, syncer, 7, always, pick("v1")); rev != "v1" || err != nil {
		t.Fatalf("Assign with a snapshot of another type returned %q %v, want v1", rev, err)
	}
	for range 3 {
		c.advance(time.Second)
		if err := table.Publish(ctx, syncer); err != nil {
			t.Fatal(err)
		}
	}
	if table.Len() != 1 || table.Loaded() {
		t.Fatalf("publishes over snapshots of another type left %d entries and loaded=%v, want the one local entry and not loaded",
			table.Len(), table.Loaded())
	}
}

func TestAPeerSnapshotWithoutTheKeyHasNoEntry(t *testing.T) {
	// The clock is under IdleTTL past the epoch, so a zero Entry would be
	// live.
	c := &clock{t: time.Unix(10, 0)}
	table := newTable(c, 'a', 1024)
	now := c.t.UnixNano()
	syncer := peerSyncer{
		LocalSyncer: local.NewLocalSyncer("l", "a"),
		peer:        Shard{Shards + 7: {Revision: "v2", AssignedAt: now, Replica: 'b', UsedAt: now}},
	}
	if entry, ok := table.Lookup(syncer, 7); ok {
		t.Fatalf("Lookup found %+v for a key the peers' shard does not hold", entry)
	}
	if entry, ok := table.Lookup(syncer, Shards+7); !ok || entry.Revision != "v2" {
		t.Fatalf("Lookup = %+v %v for the key the peers' shard holds, want v2", entry, ok)
	}
}

func TestShardIDsAreTwoHexDigits(t *testing.T) {
	for key, want := range map[uint64]string{0: "00", 10: "0a", 63: "3f", 64: "00", 127: "3f", 1<<64 - 1: "3f"} {
		if got := ShardID(key); got != want {
			t.Fatalf("ShardID(%d) = %q, want %q", key, got, want)
		}
	}
	for key := range uint64(Shards) {
		if got, want := ShardID(key), fmt.Sprintf("%02x", key); got != want {
			t.Fatalf("ShardID(%d) = %q, want %q", key, got, want)
		}
	}
}

func TestSpecKeepsTheStateKey(t *testing.T) {
	table := New(Config{StateKey: "rollout-a", IdleTTL: time.Minute, MaxSessions: 1024, Timeout: time.Second})
	if got := table.Spec().StateKey; got != "rollout-a" {
		t.Fatalf("Spec().StateKey = %q, want rollout-a", got)
	}
}

func TestAnEntryIsLiveUpToExactlyIdleTTL(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024) // IdleTTL is 1m
	mustAssign(t, table, 7, always, pick("v1"))
	c.advance(time.Minute)
	if _, ok := table.Lookup(nil, 7); !ok {
		t.Fatal("an entry used exactly IdleTTL ago expired")
	}
	c.advance(time.Nanosecond)
	if entry, ok := table.Lookup(nil, 7); ok {
		t.Fatalf("an entry used IdleTTL and 1ns ago is still live: %+v", entry)
	}
}

func TestAnotherKeyOfTheShardIsDecidedWhileAKeyCoordinates(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	store := newBlockingStore(nil)
	ctx := context.Background()
	revs := make([]string, 2)
	errs := make([]error, 2)
	var done sync.WaitGroup
	defer done.Wait()
	defer store.open()
	done.Go(func() { revs[0], _, errs[0] = table.Assign(ctx, store, 0, always, pick("v1")) })
	<-store.entered
	// Key 64 is in shard 0 too, and it reaches its own GetOrSet while key 0's
	// call is open.
	done.Go(func() { revs[1], _, errs[1] = table.Assign(ctx, store, Shards, always, pick("v2")) })
	select {
	case <-store.entered:
	case <-time.After(10 * time.Second):
		t.Fatalf("key %d was not decided while key 0 coordinated", Shards)
	}
	store.open()
	done.Wait()
	if revs[0] != "v1" || revs[1] != "v2" || errs[0] != nil || errs[1] != nil {
		t.Fatalf("the keys got %q and %q with %v and %v, want v1 and v2", revs[0], revs[1], errs[0], errs[1])
	}
}

func TestTheSpecAggregateMergesLiveCopiesOfAKey(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	now := c.t.UnixNano()
	earlier := Entry{Revision: "v1", AssignedAt: now - 10, Replica: 'c', UsedAt: now - int64(5*time.Second)}
	later := Entry{Revision: "v2", AssignedAt: now - 5, Replica: 'b', UsedAt: now}
	want := Entry{Revision: "v1", AssignedAt: now - 10, Replica: 'c', UsedAt: now}
	for _, order := range [][]any{{Shard{7: earlier}, Shard{7: later}}, {Shard{7: later}, Shard{7: earlier}}} {
		if got := table.Spec().Aggregate(order).(Shard)[7]; got != want {
			t.Fatalf("the aggregate of %v is %+v, want the earlier assignment with the latest use %+v", order, got, want)
		}
	}
}

// cancelBatchSyncer is a recordingSyncer whose SetBatch waits, while block is
// set, for its context to end and fails every shard with its error.
// It gives up after an hour, so a context that never ends fails the test
// instead of hanging it.
type cancelBatchSyncer struct {
	*recordingSyncer
	block bool
}

func (s *cancelBatchSyncer) SetBatch(ctx context.Context, spec fwkdl.CrossReplicaSpec, ids []string, timeout time.Duration) map[string]error {
	if !s.block {
		return s.recordingSyncer.SetBatch(ctx, spec, ids, timeout)
	}
	err := errors.New("the context never ended")
	select {
	case <-ctx.Done():
		err = ctx.Err()
	case <-time.After(time.Hour):
	}
	failures := map[string]error{}
	for _, id := range ids {
		failures[id] = err
	}
	return failures
}

// assertACancelledPublishResends cancels a publish whose send of shard 09 is
// blocked, and checks that the next publish sends shard 09 again.
func assertACancelledPublishResends(t *testing.T, syncer fwkdl.CrossReplicaSyncer, setBlock func(bool), sent func() []string) {
	t.Helper()
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024) // Timeout is 1s
	if err := table.Publish(context.Background(), syncer); err != nil {
		t.Fatal(err)
	}
	mustAssign(t, table, 9, always, pick("v1"))
	setBlock(true)
	ctx, cancel := context.WithCancel(context.Background())
	time.AfterFunc(100*time.Millisecond, cancel)
	start := time.Now()
	if err := table.Publish(ctx, syncer); time.Since(start) != 100*time.Millisecond || !errors.Is(err, context.Canceled) {
		t.Fatalf("a publish cancelled at 100ms ended after %s with %v, want 100ms and context.Canceled", time.Since(start), err)
	}
	setBlock(false)
	if err := table.Publish(context.Background(), syncer); err != nil {
		t.Fatal(err)
	}
	if got := sent(); len(got) != 1 || got[0] != ShardID(9) {
		t.Fatalf("the publish after the cancelled one sent %v, want %s", got, ShardID(9))
	}
}

func TestACancelledSetBatchPublishEndsAndResendsItsShards(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := &cancelBatchSyncer{recordingSyncer: &recordingSyncer{LocalSyncer: local.NewLocalSyncer("l", "a")}}
		assertACancelledPublishResends(t, s, func(block bool) { s.block = block }, s.last)
	})
}

func TestACancelledSetPublishEndsAndResendsItsShards(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := &setSyncer{LocalSyncer: local.NewLocalSyncer("l", "a")}
		assertACancelledPublishResends(t, s, func(block bool) { s.block, s.sent = block, nil }, func() []string { return s.sent })
	})
}

func TestAReadSnapshotIsIndependentOfTheTable(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	mustAssign(t, table, 7, always, pick("v1"))
	snapshot := table.Spec().Read(ShardID(7)).(Shard)
	snapshot[7] = Entry{Revision: "v9", Generation: 9}
	snapshot[Shards+7] = Entry{Revision: "v9"}
	if again := table.Spec().Read(ShardID(7)).(Shard); len(again) != 1 || again[7].Revision != "v1" {
		t.Fatalf("after changing a snapshot the next read is %+v, want key 7 on v1 only", again)
	}
	if rev, _, _ := table.Assign(context.Background(), nil, 7, always, pick("v2")); rev != "v1" || table.Len() != 1 {
		t.Fatalf("after changing a snapshot key 7 got %q with %d entries, want v1 and 1", rev, table.Len())
	}
}

func TestReusingAnAdoptedDecisionCountsAsAUse(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	store := newSharedStore()
	table := newTable(c, 'a', 1024) // IdleTTL is 1m
	ctx := context.Background()
	// While GetOrSet runs for 50s, a publish adopts another replica's v3,
	// last used when the call started.
	// v3 was assigned before v2.
	// An adopted assignment is used only when it outranks what GetOrSet made
	// public: a later one would split the session, because a replica that has
	// not received it reads v2.
	store.onGetOrSet = func() {
		store.setPeer(Shard{7: {Revision: "v3", AssignedAt: c.t.UnixNano() - 1, Replica: 'b', UsedAt: c.t.UnixNano()}})
		c.advance(50 * time.Second)
		_ = table.Publish(ctx, store)
	}
	if rev, _, err := table.Assign(ctx, store, 7, always, pick("v2")); rev != "v3" || err != nil {
		t.Fatalf("the request returned %q %v, want the adopted v3", rev, err)
	}
	// The request used v3 50s after its last use, so it is live 30s later.
	c.advance(30 * time.Second)
	if entry, ok := table.Lookup(nil, 7); !ok || entry.Revision != "v3" {
		t.Fatalf("30s after the request reused v3 the table has %+v %v, want v3 still live", entry, ok)
	}
}

func TestTablesWithDifferentStateKeysDoNotShareFirstAssignments(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	store := newSharedStore()
	newKeyed := func(key fwkdl.StateKey) *Table {
		return New(Config{StateKey: key, Replica: 'a', IdleTTL: time.Minute, MaxSessions: 1024, Timeout: time.Second, Now: c.now})
	}
	a, b := newKeyed("rollout-a"), newKeyed("rollout-b")
	assignV1Through(t, a, store, 7)
	if rev, reused, err := b.Assign(context.Background(), store, 7, always, pick("v2")); rev != "v2" || reused || err != nil {
		t.Fatalf("a table under another state key got %q reused=%v %v, want its own v2", rev, reused, err)
	}
}

func TestAssignmentsCarryTheConfiguredReplica(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'r', 1024)
	store := newSharedStore()
	ctx := context.Background()
	check := func(how string, key uint64, generation uint64) {
		t.Helper()
		if entry, _ := table.Lookup(nil, key); entry.Replica != 'r' || entry.Generation != generation {
			t.Fatalf("%s stored %+v, want replica %d at generation %d", how, entry, 'r', generation)
		}
	}
	mustAssign(t, table, 1, always, pick("v1"))
	check("a local first assignment", 1, 0)
	mustAssign(t, table, 1, except("v1"), pick("v2"))
	check("a re-pick", 1, 1)
	assignV1Through(t, table, store, 2)
	check("a coordinated first assignment", 2, 0)
	// While GetOrSet runs, a publish adopts an uncovered generation 5, so
	// settle picks again.
	store.onGetOrSet = func() {
		store.setPeer(Shard{3: {Revision: "v3", Generation: 5, AssignedAt: c.t.UnixNano(), Replica: 'b', UsedAt: c.t.UnixNano()}})
		_ = table.Publish(ctx, store)
	}
	if rev, _, err := table.Assign(ctx, store, 3, except("v3"), pick("v2")); rev != "v2" || err != nil {
		t.Fatalf("the settle re-pick returned %q %v, want v2", rev, err)
	}
	check("a re-pick in settle", 3, 6)
}

// livePeer returns peer entries for keys, assigned and last used now.
func livePeer(now time.Time, keys ...uint64) Shard {
	peer := Shard{}
	for _, key := range keys {
		peer[key] = Entry{Revision: "v1", AssignedAt: now.UnixNano(), Replica: 'b', UsedAt: now.UnixNano()}
	}
	return peer
}

func TestACancelledPublishAdoptsNoPeerEntries(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	syncer := &setSyncer{LocalSyncer: local.NewLocalSyncer("l", "a"), peer: livePeer(c.t, 7)}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	// Every shard is due and free, and the sends succeed.
	if err := table.Publish(ctx, syncer); !errors.Is(err, context.Canceled) {
		t.Fatalf("a publish with an ended context returned %v, want context.Canceled", err)
	}
	if entry, ok := table.Lookup(nil, 7); ok {
		t.Fatalf("a publish with an ended context adopted %+v", entry)
	}
}

func TestACancelledPublishWithNothingToSendReturnsTheContextError(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024) // RefreshInterval is 1s
	syncer := &setSyncer{LocalSyncer: local.NewLocalSyncer("l", "a")}
	if err := table.Publish(context.Background(), syncer); err != nil {
		t.Fatal(err)
	}
	c.advance(250 * time.Millisecond)
	syncer.sent, syncer.peer = nil, livePeer(c.t, 7)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	err := table.Publish(ctx, syncer)
	if !errors.Is(err, context.Canceled) || len(syncer.sent) != 0 {
		t.Fatalf("a publish with nothing due and an ended context returned %v after sending %v, want context.Canceled and no sends", err, syncer.sent)
	}
	// Adoption stops at the first shard, so the cancellation is reported once.
	if joined, ok := err.(interface{ Unwrap() []error }); !ok || len(joined.Unwrap()) != 1 {
		t.Fatalf("the publish returned %v, want the cancellation once", err)
	}
	if entry, ok := table.Lookup(nil, 7); ok {
		t.Fatalf("a publish with an ended context adopted %+v", entry)
	}
}

func TestAPublishCancelledDuringAdoptionStopsBeforeTheNextShard(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	syncer := &setSyncer{LocalSyncer: local.NewLocalSyncer("l", "a"), peer: livePeer(c.t, 9, 10)}
	// The context ends while adoption reads shard 0a's snapshot.
	var read []string
	syncer.onSnapshot = func(id string) {
		read = append(read, id)
		if id == ShardID(10) {
			cancel()
		}
	}
	if err := table.Publish(ctx, syncer); !errors.Is(err, context.Canceled) {
		t.Fatalf("a publish cancelled during adoption returned %v, want context.Canceled", err)
	}
	if _, ok := table.Lookup(nil, 9); !ok {
		t.Fatal("the shard adopted before the cancellation was not kept")
	}
	if entry, ok := table.Lookup(nil, 10); ok {
		t.Fatalf("the shard read when the context ended was adopted: %+v", entry)
	}
	if len(read) != 11 || read[len(read)-1] != ShardID(10) {
		t.Fatalf("adoption read the snapshots %q, want it to stop after shard 0a", read)
	}
}

func TestASetPublishWithNothingDueSendsNothingAndStillAdopts(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024) // RefreshInterval is 1s
	syncer := &setSyncer{LocalSyncer: local.NewLocalSyncer("l", "a")}
	ctx := context.Background()
	if err := table.Publish(ctx, syncer); err != nil {
		t.Fatal(err)
	}
	// Before the next refresh no shard is due, and a peer has published key 7.
	c.advance(250 * time.Millisecond)
	syncer.sent, syncer.peer = nil, livePeer(c.t, 7)
	if err := table.Publish(ctx, syncer); err != nil {
		t.Fatal(err)
	}
	if len(syncer.sent) != 0 {
		t.Fatalf("a publish with nothing due sent %v", syncer.sent)
	}
	if entry, ok := table.Lookup(nil, 7); !ok || entry.Revision != "v1" {
		t.Fatalf("a publish with nothing due left %+v %v, want the peer's v1 adopted", entry, ok)
	}
	// The adoption leaves the shard clean, so the next publish before the
	// refresh still sends nothing.
	c.advance(250 * time.Millisecond)
	syncer.sent = nil
	if err := table.Publish(ctx, syncer); err != nil {
		t.Fatal(err)
	}
	if len(syncer.sent) != 0 {
		t.Fatalf("the publish after an adoption sent %v before the refresh", syncer.sent)
	}
}

func TestNewUsesTheWallClockByDefault(t *testing.T) {
	table := New(Config{StateKey: "test", Replica: 'a', IdleTTL: time.Minute, MaxSessions: 1024, Timeout: time.Second})
	before := time.Now().UnixNano()
	mustAssign(t, table, 7, always, pick("v1"))
	after := time.Now().UnixNano()
	if entry, _ := table.Lookup(nil, 7); entry.AssignedAt < before || entry.AssignedAt > after {
		t.Fatalf("the assignment is stamped %d, want the wall clock between %d and %d", entry.AssignedAt, before, after)
	}
}

// unreadySnapshotSyncer serves a peer shard for every ID, but reports that it
// has no snapshot.
type unreadySnapshotSyncer struct {
	*local.LocalSyncer
	peer Shard
}

func (s unreadySnapshotSyncer) PeerSnapshot(fwkdl.CrossReplicaSpec, string) (any, uint64, bool) {
	return s.peer, 1, false
}

func TestAPeerSnapshotReportedAsMissingIsIgnored(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	syncer := unreadySnapshotSyncer{LocalSyncer: local.NewLocalSyncer("l", "a"), peer: livePeer(c.t, 7)}
	if entry, ok := table.Lookup(syncer, 7); ok {
		t.Fatalf("Lookup used %+v from a snapshot the syncer reported as missing", entry)
	}
	if err := table.Publish(context.Background(), syncer); err != nil {
		t.Fatal(err)
	}
	if entry, ok := table.Lookup(nil, 7); ok {
		t.Fatalf("Publish adopted %+v from a snapshot the syncer reported as missing", entry)
	}
}

func TestAnUncoveredFirstAssignmentOfAnotherReplicaIsReplacedWithTheRequestsOwnPick(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	store := newSharedStore()
	a, b := newTable(c, 'a', 1024), newTable(c, 'b', 1024)
	ctx := context.Background()
	if rev, _, err := b.Assign(ctx, store, 7, always, pick("v1")); rev != "v1" || err != nil {
		t.Fatalf("b assigned %q %v", rev, err)
	}
	rev, reused, err := a.Assign(ctx, store, 7, except("v1"), pick("v2"))
	if rev != "v2" || reused || err != nil {
		t.Fatalf("a returned %q reused=%v %v, want its own v2", rev, reused, err)
	}
	if entry, _ := a.Lookup(nil, 7); entry.Revision != "v2" || entry.Generation != 1 {
		t.Fatalf("a stores %+v, want v2 one generation above b's v1", entry)
	}
}

func TestAShardWithRoomKeepsIdleEntriesUntilItNeedsTheirSlots(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024) // 16 per shard, IdleTTL is 1m
	mustAssign(t, table, 7, always, pick("v1"))
	c.advance(2 * time.Minute)
	// A new key in a shard with room does not sweep it.
	// The idle entry is dropped by the next publish's adoption, or when the
	// shard is full.
	mustAssign(t, table, Shards+7, always, pick("v2"))
	if n := len(table.Spec().Read(ShardID(7)).(Shard)); n != 2 {
		t.Fatalf("shard 07 holds %d entries, want the idle key 7 still there next to the new key", n)
	}
}

func TestAnUncoveredCandidateWithNoRepickIsNotStored(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	store := newSharedStore()
	// v2 loses coverage while GetOrSet runs, and no revision is covered after.
	lost := false
	store.onGetOrSet = func() { lost = true }
	picks := []string{"v2", ""}
	next := func() string { r := picks[0]; picks = picks[1:]; return r }
	if rev, _, err := table.Assign(context.Background(), store, 7, func(string) bool { return !lost }, next); rev != "" || err != nil {
		t.Fatalf("the request returned %q %v, want no revision", rev, err)
	}
	if entry, ok := table.Lookup(nil, 7); ok {
		t.Fatalf("the table stores %+v, want nothing for a candidate that lost coverage", entry)
	}
}
