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
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/local"
)

type clock struct{ t time.Time }

func (c *clock) now() time.Time          { return c.t }
func (c *clock) advance(d time.Duration) { c.t = c.t.Add(d) }
func always(string) bool                 { return true }
func except(revision string) func(string) bool {
	return func(r string) bool { return r != revision }
}
func pick(revision string) func() string { return func() string { return revision } }

func newTable(c *clock, replica uint64, maxSessions int) *Table {
	return New(Config{
		StateKey:    "test",
		Replica:     replica,
		IdleTTL:     time.Minute,
		MaxSessions: maxSessions,
		Timeout:     time.Second,
		// RefreshInterval is the default of 1s.
		Now: c.now,
	})
}

// mustAssign assigns key with no syncer and fails the test on an error.
func mustAssign(t *testing.T, table *Table, key uint64, covered func(string) bool, pick func() string) {
	t.Helper()
	if _, _, err := table.Assign(context.Background(), nil, key, covered, pick); err != nil {
		t.Fatal(err)
	}
}

func TestMergeIsOrderIndependent(t *testing.T) {
	entries := []Entry{
		{Revision: "v1", Generation: 0, AssignedAt: 10, Replica: 'a', UsedAt: 50},
		{Revision: "v2", Generation: 0, AssignedAt: 20, Replica: 'b', UsedAt: 70},
		{Revision: "v2", Generation: 0, AssignedAt: 10, Replica: 'c', UsedAt: 30},
		{Revision: "v3", Generation: 1, AssignedAt: 90, Replica: 'd', UsedAt: 60},
		{Revision: "v1", Generation: 1, AssignedAt: 90, Replica: 'd', UsedAt: 40},
	}
	want := Entry{Revision: "v1", Generation: 1, AssignedAt: 90, Replica: 'd', UsedAt: 70}
	// Every entry is live at the table's clock.
	aggregate := newTable(&clock{t: time.Unix(0, 100)}, 'a', 1024).Spec().Aggregate
	permute(entries, func(order []Entry) {
		values := make([]any, 0, 2*len(order))
		for _, e := range order {
			// Each entry arrives twice and inside nested aggregates.
			values = append(values, Shard{1: e}, aggregate([]any{Shard{1: e}}))
		}
		if got := aggregate(values).(Shard)[1]; got != want {
			t.Fatalf("order %v merged to %+v, want %+v", order, got, want)
		}
	})
}

func permute(entries []Entry, visit func([]Entry)) {
	if len(entries) <= 1 {
		visit(entries)
		return
	}
	for i := range entries {
		rest := append(append([]Entry{}, entries[:i]...), entries[i+1:]...)
		permute(rest, func(tail []Entry) { visit(append([]Entry{entries[i]}, tail...)) })
	}
}

func TestMergeRanksGenerationThenTimeThenReplica(t *testing.T) {
	older := Entry{Revision: "v1", AssignedAt: 5, Replica: 'z'}
	newer := Entry{Revision: "v2", AssignedAt: 6, Replica: 'a'}
	if got := Merge(newer, older); got.Revision != "v1" {
		t.Fatalf("the earlier assignment lost: %+v", got)
	}
	repick := Entry{Revision: "v2", Generation: 1, AssignedAt: 99}
	if got := Merge(older, repick); got.Revision != "v2" {
		t.Fatalf("a re-pick lost to the generation it replaced: %+v", got)
	}
	tieA := Entry{Revision: "v2", AssignedAt: 5, Replica: 'a'}
	if got := Merge(older, tieA); got.Replica != 'a' {
		t.Fatalf("an AssignedAt tie was not broken by replica: %+v", got)
	}
	// Entries that differ only in revision keep the smaller one, in either
	// order.
	v1, v2 := Entry{Revision: "v1", AssignedAt: 5, Replica: 'a'}, Entry{Revision: "v2", AssignedAt: 5, Replica: 'a'}
	if a, b := Merge(v1, v2), Merge(v2, v1); a.Revision != "v1" || b.Revision != "v1" {
		t.Fatalf("a tie on everything but the revision merged to %+v and %+v, want v1", a, b)
	}
}

func TestAssignKeepsACoveredAssignmentAndRepicksOnce(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	ctx := context.Background()
	if rev, reused, err := table.Assign(ctx, nil, 7, always, pick("v1")); rev != "v1" || reused || err != nil {
		t.Fatalf("first assignment = %q %v %v", rev, reused, err)
	}
	if rev, reused, _ := table.Assign(ctx, nil, 7, always, pick("v2")); rev != "v1" || !reused {
		t.Fatalf("covered assignment = %q %v, want v1 reused", rev, reused)
	}
	if rev, reused, _ := table.Assign(ctx, nil, 7, except("v1"), pick("v2")); rev != "v2" || reused {
		t.Fatalf("after v1 lost coverage = %q %v, want v2", rev, reused)
	}
	if rev, _, _ := table.Assign(ctx, nil, 7, always, pick("v1")); rev != "v2" {
		t.Fatalf("returned to %q after v1 regained coverage", rev)
	}
	entry, _ := table.Lookup(nil, 7)
	if entry.Generation != 1 {
		t.Fatalf("re-pick generation %d, want 1", entry.Generation)
	}
}

func TestStaleLowerGenerationDoesNotReturn(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	ctx := context.Background()
	mustAssign(t, table, 7, always, pick("v1"))
	mustAssign(t, table, 7, except("v1"), pick("v2"))
	// A lagging peer delivers the generation-0 entry with a later use.
	stale := Entry{Revision: "v1", AssignedAt: 1, Replica: 'b', UsedAt: c.t.UnixNano() + 1}
	syncer := peerSyncer{LocalSyncer: local.NewLocalSyncer("l", "a"), peer: Shard{7: stale}}
	if rev, _, _ := table.Assign(ctx, syncer, 7, always, pick("v1")); rev != "v2" {
		t.Fatalf("stale generation 0 in the peers' shard brought the key back to %q", rev)
	}
	if err := table.Publish(ctx, syncer); err != nil {
		t.Fatal(err)
	}
	if rev, _, _ := table.Assign(ctx, nil, 7, always, pick("v1")); rev != "v2" {
		t.Fatalf("stale generation 0 adopted by a publish brought the key back to %q", rev)
	}
}

func TestIdleTTLCountsOnlyUses(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	ctx := context.Background()
	syncer := local.NewLocalSyncer("l", "a")
	mustAssign(t, table, 7, always, pick("v1"))
	for range 3 {
		c.advance(50 * time.Second)
		if rev, reused, _ := table.Assign(ctx, nil, 7, always, pick("v2")); rev != "v1" || !reused {
			t.Fatalf("a used session lost its assignment: %q %v", rev, reused)
		}
	}
	// Publishing is not a use.
	c.advance(40 * time.Second)
	if err := table.Publish(ctx, syncer); err != nil {
		t.Fatal(err)
	}
	c.advance(30 * time.Second)
	if err := table.Publish(ctx, syncer); err != nil {
		t.Fatal(err)
	}
	if _, ok := table.Lookup(nil, 7); ok {
		t.Fatal("an idle session outlived IdleTTL through publishing")
	}
	if table.Len() != 0 {
		t.Fatalf("publish kept %d idle entries", table.Len())
	}
	if rev, reused, _ := table.Assign(ctx, nil, 7, always, pick("v2")); rev != "v2" || reused {
		t.Fatalf("an expired session was not reassigned: %q %v", rev, reused)
	}
}

func TestFullShardRejectsNewKeysWithoutGrowing(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', Shards) // one entry per shard
	ctx := context.Background()
	if _, _, err := table.Assign(ctx, nil, 0, always, pick("v1")); err != nil {
		t.Fatal(err)
	}
	rev, _, err := table.Assign(ctx, nil, Shards, always, pick("v2"))
	if !errors.Is(err, ErrFull) || rev != "v2" {
		t.Fatalf("second key in a full shard = %q %v, want v2 and ErrFull", rev, err)
	}
	if table.Len() != 1 {
		t.Fatalf("a full table grew to %d entries", table.Len())
	}
	c.advance(2 * time.Minute)
	if _, _, err := table.Assign(ctx, nil, Shards, always, pick("v2")); err != nil {
		t.Fatalf("an idle entry did not make room: %v", err)
	}
}

func TestFirstAssignmentUsesGetOrSet(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	store := newSharedStore()
	a, b := newTable(c, 'a', 1024), newTable(c, 'b', 1024)
	ctx := context.Background()
	if rev, _, _ := a.Assign(ctx, store, 7, always, pick("v1")); rev != "v1" {
		t.Fatalf("a assigned %q", rev)
	}
	rev, reused, err := b.Assign(ctx, store, 7, always, pick("v2"))
	if rev != "v1" || !reused || err != nil {
		t.Fatalf("b's first request = %q %v %v, want a's v1", rev, reused, err)
	}
}

type failingSyncer struct{ *sharedStore }

func (failingSyncer) GetOrSet(context.Context, fwkdl.StateKey, string, any) (any, bool, error) {
	return nil, false, errors.New("store unavailable")
}

func TestFailedGetOrSetKeepsTheLocalPick(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	rev, _, err := table.Assign(context.Background(), failingSyncer{newSharedStore()}, 7, always, pick("v1"))
	if rev != "v1" || err == nil {
		t.Fatalf("failed GetOrSet = %q %v, want v1 and the error", rev, err)
	}
	if _, ok := table.Lookup(nil, 7); !ok {
		t.Fatal("the local pick was not stored")
	}
}

// peerSyncer serves a fixed peer shard for every shard ID.
type peerSyncer struct {
	*local.LocalSyncer
	peer Shard
}

func (s peerSyncer) PeerSnapshot(fwkdl.CrossReplicaSpec, string) (any, uint64, bool) {
	return s.peer, 1, true
}

func TestAdoptingAPeerEntryIsNotAUse(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	ctx := context.Background()
	syncer := peerSyncer{
		LocalSyncer: local.NewLocalSyncer("l", "a"),
		peer:        Shard{7: {Revision: "v1", AssignedAt: c.t.UnixNano(), Replica: 'b', UsedAt: c.t.UnixNano()}},
	}
	c.advance(40 * time.Second)
	if err := table.Publish(ctx, syncer); err != nil {
		t.Fatal(err)
	}
	if table.Len() != 1 {
		t.Fatalf("the live peer entry was not adopted: %d entries", table.Len())
	}
	c.advance(30 * time.Second)
	if err := table.Publish(ctx, syncer); err != nil {
		t.Fatal(err)
	}
	if entry, ok := table.Lookup(syncer, 7); ok {
		t.Fatalf("a session idle past IdleTTL is still assigned: %+v", entry)
	}
	if table.Len() != 0 {
		t.Fatalf("the idle adopted entry was kept: %d entries", table.Len())
	}
}

func TestLookupExpiresIdleEntriesBeforeAnySweep(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	mustAssign(t, table, 7, always, pick("v1"))
	c.advance(2 * time.Minute)
	if _, ok := table.Lookup(nil, 7); ok {
		t.Fatal("Lookup returned an entry idle past IdleTTL")
	}
}

func TestPublishSendsOnlyChangedShardsBetweenRefreshes(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	ctx := context.Background()
	syncer := &recordingSyncer{LocalSyncer: local.NewLocalSyncer("l", "a")}
	mustAssign(t, table, 1, always, pick("v1"))
	if err := table.Publish(ctx, syncer); err != nil {
		t.Fatal(err)
	}
	if got := len(syncer.last()); got != Shards {
		t.Fatalf("the first publish sent %d shards, want all %d", got, Shards)
	}

	sent := len(syncer.batches)
	c.advance(250 * time.Millisecond)
	// A request on a known session changes only its last use.
	mustAssign(t, table, 1, always, pick("v2"))
	if err := table.Publish(ctx, syncer); err != nil {
		t.Fatal(err)
	}
	if len(syncer.batches) != sent {
		t.Fatalf("an unchanged table sent %v", syncer.last())
	}

	c.advance(250 * time.Millisecond)
	mustAssign(t, table, 7, always, pick("v1"))
	mustAssign(t, table, 1, except("v1"), pick("v2"))
	if err := table.Publish(ctx, syncer); err != nil {
		t.Fatal(err)
	}
	if got := syncer.last(); len(got) != 2 || got[0] != ShardID(1) || got[1] != ShardID(7) {
		t.Fatalf("a new session and a re-pick sent %v, want shards %s and %s", got, ShardID(1), ShardID(7))
	}

	c.advance(500 * time.Millisecond)
	if err := table.Publish(ctx, syncer); err != nil {
		t.Fatal(err)
	}
	if got := len(syncer.last()); got != Shards {
		t.Fatalf("the refresh after RefreshInterval sent %d shards, want all %d", got, Shards)
	}
}

func TestPublishResendsAShardWhoseSendFailed(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	ctx := context.Background()
	syncer := &recordingSyncer{LocalSyncer: local.NewLocalSyncer("l", "a")}
	if err := table.Publish(ctx, syncer); err != nil {
		t.Fatal(err)
	}
	mustAssign(t, table, 7, always, pick("v1"))
	syncer.fail = map[string]error{ShardID(7): errors.New("queue full")}
	c.advance(250 * time.Millisecond)
	if err := table.Publish(ctx, syncer); err == nil {
		t.Fatal("a failed shard was not reported")
	}
	syncer.fail = nil
	sent := len(syncer.batches)
	c.advance(250 * time.Millisecond)
	if err := table.Publish(ctx, syncer); err != nil {
		t.Fatal(err)
	}
	if len(syncer.batches) != sent+1 {
		t.Fatal("the shard whose send failed was not sent again")
	}
	if got := syncer.last(); len(got) != 1 || got[0] != ShardID(7) {
		t.Fatalf("after a failed send the next publish sent %v, want %s", got, ShardID(7))
	}
}

func TestAnExpiredEntryDoesNotReturnBeforeASweep(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	ctx := context.Background()
	mustAssign(t, table, 7, always, pick("v1"))
	// The session returns after IdleTTL, and no Publish has swept its entry.
	c.advance(2 * time.Minute)
	rev, reused, err := table.Assign(ctx, nil, 7, always, pick("v2"))
	if err != nil || rev != "v2" || reused {
		t.Fatalf("the returning session got %q %v %v, want a new assignment to v2", rev, reused, err)
	}
	if rev, _, _ := table.Assign(ctx, nil, 7, always, pick("v3")); rev != "v2" {
		t.Fatalf("the next request got %q, want v2: the expired assignment came back", rev)
	}
}

func TestSpecAggregateIgnoresExpiredCopies(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	now := c.t.UnixNano()
	expired := Entry{Revision: "v1", Generation: 3, AssignedAt: 1, Replica: 'b', UsedAt: now - (2 * time.Minute).Nanoseconds()}
	live := Entry{Revision: "v2", AssignedAt: now, Replica: 'c', UsedAt: now}
	// Key 9 has only an expired copy.
	aggregate := table.Spec().Aggregate([]any{Shard{7: expired, 9: expired}, Shard{7: live}}).(Shard)
	if got := aggregate[7]; got != live {
		t.Fatalf("the peer aggregate has %+v for key 7, want the live copy %+v", got, live)
	}
	if got, ok := aggregate[9]; ok {
		t.Fatalf("the peer aggregate has %+v for key 9, whose only copy expired", got)
	}
}

// gate holds the first of several concurrent picks.
type gate struct {
	once    sync.Once
	entered chan struct{}
	release chan struct{}
}

func newGate() *gate {
	return &gate{entered: make(chan struct{}), release: make(chan struct{})}
}

// pick returns a pick of revision.
// The first pick to run closes entered and waits for release, so the other
// callers start while a decision is held.
// They queue on the key's decision lock, and the assertions hold in any order
// they are served.
func (g *gate) pick(revision string) func() string {
	return func() string {
		first := false
		g.once.Do(func() {
			first = true
			close(g.entered)
		})
		if first {
			<-g.release
		}
		return revision
	}
}

// assertConcurrentDecisionsAgree runs eight decisions on key 7 at once and
// checks that each caller gets the revision the table stores.
func assertConcurrentDecisionsAgree(t *testing.T, table *Table, covered func(string) bool) {
	t.Helper()
	const callers = 8
	got := make([]string, callers)
	g := newGate()
	var wg sync.WaitGroup
	assign := func(i int) {
		got[i], _, _ = table.Assign(context.Background(), nil, 7, covered, g.pick(fmt.Sprintf("v%d", i+1)))
	}
	wg.Go(func() { assign(0) })
	<-g.entered
	for i := 1; i < callers; i++ {
		wg.Go(func() { assign(i) })
	}
	// The first decision is released only once every other caller waits for
	// the key's decision lock.
	waitForLockWaiters(t, "stickytable.(*Table).Assign(", callers-1, nil)
	close(g.release)
	wg.Wait()
	stored, ok := table.Lookup(nil, 7)
	if !ok {
		t.Fatal("no assignment stored")
	}
	for i, rev := range got {
		if rev != stored.Revision {
			t.Fatalf("caller %d got %q, but the table stores %q", i, rev, stored.Revision)
		}
	}
}

func TestConcurrentFirstAssignmentsReturnTheStoredRevision(t *testing.T) {
	table := New(Config{StateKey: "test", Replica: 'a', IdleTTL: time.Minute, MaxSessions: 1024, Timeout: time.Second})
	assertConcurrentDecisionsAgree(t, table, always)
}

func TestConcurrentRepicksReturnTheStoredRevision(t *testing.T) {
	table := New(Config{StateKey: "test", Replica: 'a', IdleTTL: time.Minute, MaxSessions: 1024, Timeout: time.Second})
	mustAssign(t, table, 7, always, pick("v0"))
	assertConcurrentDecisionsAgree(t, table, except("v0"))
}

// fromAPeer serves every shard as published by one peer.
func fromAPeer(spec fwkdl.CrossReplicaSpec, _ string) any { return spec.Aggregate([]any{Shard{}}) }

func TestLoadedAfterTwoSuccessfulRefreshes(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	ctx := context.Background()
	syncer := &recordingSyncer{LocalSyncer: local.NewLocalSyncer("l", "a"), peer: fromAPeer}
	if err := table.Publish(ctx, syncer); err != nil {
		t.Fatal(err)
	}
	c.advance(250 * time.Millisecond)
	if err := table.Publish(ctx, syncer); err != nil {
		t.Fatal(err)
	}
	if table.Loaded() {
		t.Fatal("loaded before peers refreshed after this replica's first refresh")
	}
	// A refresh with a failed shard does not count.
	syncer.fail = map[string]error{ShardID(3): errors.New("timeout")}
	c.advance(time.Second)
	_ = table.Publish(ctx, syncer)
	if table.Loaded() {
		t.Fatal("a failed refresh counted")
	}
	syncer.fail = nil
	c.advance(time.Second)
	if err := table.Publish(ctx, syncer); err != nil {
		t.Fatal(err)
	}
	if !table.Loaded() {
		t.Fatal("not loaded after two successful refreshes")
	}
}

func TestLookupIgnoresAnExpiredLocalCopy(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	mustAssign(t, table, 7, always, pick("v1"))
	c.advance(2 * time.Minute)
	now := c.t.UnixNano()
	syncer := peerSyncer{
		LocalSyncer: local.NewLocalSyncer("l", "a"),
		peer:        Shard{7: {Revision: "v2", AssignedAt: now, Replica: 'b', UsedAt: now}},
	}
	if entry, ok := table.Lookup(syncer, 7); !ok || entry.Revision != "v2" {
		t.Fatalf("Lookup = %+v %v, want the peer's live v2 over the expired local v1", entry, ok)
	}
}

func TestAdoptionReplacesAnExpiredLocalCopy(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	mustAssign(t, table, 7, always, pick("v1"))
	c.advance(2 * time.Minute)
	now := c.t.UnixNano()
	syncer := peerSyncer{
		LocalSyncer: local.NewLocalSyncer("l", "a"),
		peer:        Shard{7: {Revision: "v2", AssignedAt: now, Replica: 'b', UsedAt: now}},
	}
	if err := table.Publish(context.Background(), syncer); err != nil {
		t.Fatal(err)
	}
	if entry, ok := table.Lookup(nil, 7); !ok || entry.Revision != "v2" {
		t.Fatalf("after adoption the local entry is %+v %v, want the peer's live v2", entry, ok)
	}
}

// sharedStore is a store-backed syncer for tests: it shares state with peers,
// serves the peer shard set with setPeer, and counts GetOrSet calls.
// onGetOrSet, when set, runs inside GetOrSet.
type sharedStore struct {
	*local.LocalSyncer
	mu         sync.Mutex
	peer       Shard
	calls      int
	onGetOrSet func()
}

func newSharedStore() *sharedStore {
	return &sharedStore{LocalSyncer: local.NewLocalSyncer("shared", "shared")}
}

func (s *sharedStore) setPeer(peer Shard) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.peer = peer
}

func (s *sharedStore) PeerSnapshot(fwkdl.CrossReplicaSpec, string) (any, uint64, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.peer == nil {
		return nil, 0, false
	}
	return s.peer, 1, true
}

func (s *sharedStore) GetOrSet(ctx context.Context, key fwkdl.StateKey, id string, candidate any) (any, bool, error) {
	s.mu.Lock()
	s.calls++
	hook := s.onGetOrSet
	s.mu.Unlock()
	if hook != nil {
		hook()
	}
	return s.LocalSyncer.GetOrSet(ctx, key, id, candidate)
}

func (s *sharedStore) getOrSetCalls() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.calls
}

// countingLocal counts GetOrSet calls on a syncer that shares nothing with
// peers.
type countingLocal struct {
	*local.LocalSyncer
	calls int
}

func (s *countingLocal) GetOrSet(ctx context.Context, key fwkdl.StateKey, id string, candidate any) (any, bool, error) {
	s.calls++
	return s.LocalSyncer.GetOrSet(ctx, key, id, candidate)
}

func TestASyncerWithoutPeersIsNotAskedToCoordinate(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	syncer := &countingLocal{LocalSyncer: local.NewLocalSyncer("l", "a")}
	for key := range uint64(10) {
		if _, _, err := table.Assign(context.Background(), syncer, key, always, pick("v1")); err != nil {
			t.Fatal(err)
		}
	}
	if syncer.calls != 0 {
		t.Fatalf("a syncer that cannot expire coordination entries got %d GetOrSet calls", syncer.calls)
	}
}

func TestAFullShardRejectsANewKeyBeforeCoordinating(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', Shards) // one entry per shard
	store := newSharedStore()
	ctx := context.Background()
	if _, _, err := table.Assign(ctx, store, 0, always, pick("v1")); err != nil {
		t.Fatal(err)
	}
	calls := store.getOrSetCalls()
	if _, _, err := table.Assign(ctx, store, Shards, always, pick("v1")); !errors.Is(err, ErrFull) {
		t.Fatalf("a new key in a full shard returned %v, want ErrFull", err)
	}
	if got := store.getOrSetCalls() - calls; got != 0 {
		t.Fatalf("a key rejected as full made %d GetOrSet calls", got)
	}
	// The rejection releases the shard, so the next decision on it goes ahead.
	next, cancel := context.WithTimeout(ctx, time.Second)
	defer cancel()
	if rev, _, err := table.Assign(next, store, 0, always, pick("v2")); rev != "v1" || err != nil {
		t.Fatalf("the shard's next decision returned %q %v, want v1 kept", rev, err)
	}
}

func TestAdoptionDuringADecisionDoesNotReturnAnUncoveredRevision(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	store := newSharedStore()
	ctx := context.Background()
	mustAssign(t, table, 7, always, pick("v1"))
	onlyV2 := func(r string) bool { return r == "v2" }
	// While the re-pick decides, a publish tries to adopt a peer's later
	// generation on v3, which is not covered either.
	// The pick returns once the publish waits on a lock or has finished, so
	// an adoption that does not wait for the decision lands before the store.
	// The re-pick is coordinated, so the adoption lands while GetOrSet runs
	// and settle picks again above it.
	done := make(chan struct{})
	picks := 0
	pickDuringAdoption := func() string {
		picks++
		if picks > 1 {
			return "v2"
		}
		store.setPeer(Shard{7: {Revision: "v3", Generation: 5, AssignedAt: c.t.UnixNano(), Replica: 'b', UsedAt: c.t.UnixNano()}})
		go func() {
			defer close(done)
			_ = table.Publish(ctx, store)
		}()
		waitForAPublishToWait(t, done)
		return "v2"
	}
	rev, _, err := table.Assign(ctx, store, 7, onlyV2, pickDuringAdoption)
	<-done
	if err != nil || rev != "v2" {
		t.Fatalf("the re-pick returned %q %v, want the covered v2", rev, err)
	}
	if entry, _ := table.Lookup(nil, 7); entry.Revision != "v2" || entry.Generation != 6 {
		t.Fatalf("the table stores %+v after the publish, want v2 one generation above the adopted v3", entry)
	}
}

// waitForAPublishToWait returns once a Publish waits for a lock, or once
// done is closed.
func waitForAPublishToWait(t *testing.T, done <-chan struct{}) {
	t.Helper()
	waitForLockWaiters(t, "stickytable.(*Table).Publish(", 1, done)
}

// waitForLockWaiters returns once n goroutines whose stacks hold frame wait
// for a shard's decision lock, or once done is closed.
// It reads the goroutine stacks, so it works outside a synctest bubble.
// A nil done is never closed.
// It fails the test after 10s.
func waitForLockWaiters(t *testing.T, frame string, n int, done <-chan struct{}) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	buf := make([]byte, 1<<20)
	for {
		if done != nil {
			select {
			case <-done:
				return
			default:
			}
		}
		size := runtime.Stack(buf, true)
		waiting := 0
		for _, g := range strings.Split(string(buf[:size]), "\n\n") {
			blocked := strings.Contains(g, "[chan send") || strings.Contains(g, "[select")
			if blocked && strings.Contains(g, "stickytable.shardLock.lock(") && strings.Contains(g, frame) {
				waiting++
			}
		}
		if waiting >= n {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("after 10s %d goroutines in %s wait for a shard's decision lock, want %d", waiting, frame, n)
		}
		runtime.Gosched()
	}
}

func TestCoordinatedAssignmentRechecksCoverageAfterGetOrSet(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	store := newSharedStore()
	ctx := context.Background()
	// While GetOrSet runs, a publish adopts a peer's generation 5 on v3, which
	// is not covered.
	store.onGetOrSet = func() {
		store.setPeer(Shard{7: {Revision: "v3", Generation: 5, AssignedAt: c.t.UnixNano(), Replica: 'b', UsedAt: c.t.UnixNano()}})
		_ = table.Publish(ctx, store)
	}
	rev, _, err := table.Assign(ctx, store, 7, func(r string) bool { return r != "v3" }, pick("v2"))
	if err != nil || rev != "v2" {
		t.Fatalf("the first assignment returned %q %v, want the covered v2", rev, err)
	}
	if entry, _ := table.Lookup(nil, 7); entry.Revision != "v2" || entry.Generation != 6 {
		t.Fatalf("the table stores %+v, want a re-pick to v2 at generation 6", entry)
	}
}

func TestLoadedNeedsEveryShardFromAPeer(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	syncer := &recordingSyncer{LocalSyncer: local.NewLocalSyncer("l", "a")}
	refresh := func() {
		c.advance(time.Second)
		if err := table.Publish(context.Background(), syncer); err != nil {
			t.Fatal(err)
		}
	}
	// The sends succeed, and no peer publishes.
	syncer.peer = func(spec fwkdl.CrossReplicaSpec, _ string) any { return spec.Aggregate(nil) }
	refresh()
	refresh()
	refresh()
	if table.Loaded() {
		t.Fatal("loaded after successful refreshes with no peer behind any shard")
	}
	syncer.peer = func(spec fwkdl.CrossReplicaSpec, id string) any {
		if id == ShardID(3) {
			return spec.Aggregate(nil)
		}
		return fromAPeer(spec, id)
	}
	refresh()
	if table.Loaded() {
		t.Fatal("loaded with no peer behind shard 03")
	}
	syncer.peer = fromAPeer
	refresh()
	if !table.Loaded() {
		t.Fatal("not loaded once a peer published every shard")
	}
}

func TestTheTableHoldsExactlyMaxSessions(t *testing.T) {
	for _, tc := range []struct {
		maxSessions int
		// The first wide shards hold wideCap sessions each, and the others
		// hold narrowCap.
		wide, wideCap, narrowCap int
	}{
		{maxSessions: 1, wide: 1, wideCap: 1, narrowCap: 0},
		// 100 is one per shard and 36 more for shards 00 to 23.
		{maxSessions: 100, wide: 36, wideCap: 2, narrowCap: 1},
	} {
		maxSessions := tc.maxSessions
		t.Run(fmt.Sprintf("max_%d", maxSessions), func(t *testing.T) {
			c := &clock{t: time.Unix(1000, 0)}
			ctx := context.Background()

			assigned := newTable(c, 'a', maxSessions)
			for key := range uint64(1000) {
				if _, _, err := assigned.Assign(ctx, nil, key, always, pick("v1")); err != nil && !errors.Is(err, ErrFull) {
					t.Fatal(err)
				}
			}
			assertFilled(t, "Assign", assigned, maxSessions, tc.wide, tc.wideCap, tc.narrowCap)

			// A peer publishes 1000 sessions, spread over every shard.
			peer := map[string]Shard{}
			for key := range uint64(1000) {
				id := ShardID(key)
				if peer[id] == nil {
					peer[id] = Shard{}
				}
				peer[id][key] = Entry{Revision: "v1", AssignedAt: c.t.UnixNano(), Replica: 'b', UsedAt: c.t.UnixNano()}
			}
			adopted := newTable(c, 'a', maxSessions)
			syncer := &recordingSyncer{
				LocalSyncer: local.NewLocalSyncer("l", "a"),
				peer:        func(_ fwkdl.CrossReplicaSpec, id string) any { return peer[id] },
			}
			if err := adopted.Publish(ctx, syncer); err != nil {
				t.Fatal(err)
			}
			assertFilled(t, "adoption", adopted, maxSessions, tc.wide, tc.wideCap, tc.narrowCap)
		})
	}
}

// assertFilled checks that table holds maxSessions entries, wideCap in each
// of the first wide shards and narrowCap in each of the others.
func assertFilled(t *testing.T, how string, table *Table, maxSessions, wide, wideCap, narrowCap int) {
	t.Helper()
	if n := table.Len(); n != maxSessions {
		t.Fatalf("%s stored %d sessions from 1000 keys, want maxSessions %d", how, n, maxSessions)
	}
	for i := range Shards {
		want := narrowCap
		if i < wide {
			want = wideCap
		}
		if n := len(table.Spec().Read(ShardID(uint64(i))).(Shard)); n != want {
			t.Fatalf("%s stored %d sessions in shard %s, want %d", how, n, ShardID(uint64(i)), want)
		}
	}
}

func TestARepickOverARejectedFirstAssignmentOutranksItsLateCopy(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	store := newSharedStore()
	a, b := newTable(c, 'a', 1024), newTable(c, 'b', 1024)
	ctx := context.Background()
	if rev, _, err := b.Assign(ctx, store, 7, always, pick("v1")); rev != "v1" || err != nil {
		t.Fatalf("b assigned %q %v", rev, err)
	}
	held, _ := b.Lookup(nil, 7)
	c.advance(time.Second)
	// a sees v1 uncovered before b's shard reaches it, and picks v2.
	if rev, _, err := a.Assign(ctx, store, 7, except("v1"), pick("v2")); rev != "v2" || err != nil {
		t.Fatalf("a's first request = %q %v, want v2", rev, err)
	}
	// b's entry arrives late, and v1 is covered again.
	store.setPeer(Shard{7: held})
	if err := a.Publish(ctx, store); err != nil {
		t.Fatal(err)
	}
	if rev, _, _ := a.Assign(ctx, store, 7, always, pick("v1")); rev != "v2" {
		t.Fatalf("the session went back to %q after the rejected assignment arrived late, want v2", rev)
	}
}

func TestADecisionAdoptedDuringGetOrSetIsKept(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	store := newSharedStore()
	a, b := newTable(c, 'a', 1024), newTable(c, 'b', 1024)
	ctx := context.Background()
	if rev, _, err := b.Assign(ctx, store, 7, always, pick("v1")); rev != "v1" || err != nil {
		t.Fatalf("b assigned %q %v", rev, err)
	}
	c.advance(time.Second)
	// While a's GetOrSet runs, a publish adopts another replica's re-pick of
	// the key to v3, which a's request also covers.
	store.onGetOrSet = func() {
		store.setPeer(Shard{7: {Revision: "v3", Generation: 1, AssignedAt: c.t.UnixNano() + 1, Replica: 'c', UsedAt: c.t.UnixNano()}})
		_ = a.Publish(ctx, store)
	}
	rev, reused, err := a.Assign(ctx, store, 7, except("v1"), pick("v2"))
	stored, _ := a.Lookup(nil, 7)
	if err != nil || rev != "v3" || !reused || stored.Revision != "v3" {
		t.Fatalf("a returned %q reused=%v %v and stores %q, want the v3 decision adopted while GetOrSet ran, reused", rev, reused, err, stored.Revision)
	}
}

func TestAdoptionReplacesExpiredLocalEntriesInAFullShard(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', Shards) // one entry per shard
	mustAssign(t, table, 0, always, pick("v1"))
	c.advance(2 * time.Minute) // past the idle TTL
	live := Entry{Revision: "v2", AssignedAt: c.t.UnixNano(), Replica: 'b', UsedAt: c.t.UnixNano()}
	syncer := &recordingSyncer{
		LocalSyncer: local.NewLocalSyncer("l", "a"),
		peer: func(_ fwkdl.CrossReplicaSpec, id string) any {
			if id == ShardID(0) {
				return Shard{Shards: live}
			}
			return Shard{}
		},
	}
	if err := table.Publish(context.Background(), syncer); err != nil {
		t.Fatal(err)
	}
	if entry, ok := table.Lookup(nil, Shards); !ok || entry.Revision != "v2" {
		t.Fatalf("the live peer entry was not adopted into a shard full of expired entries: %+v %v", entry, ok)
	}
}

func TestAdoptionIntoAShortShardKeepsTheMostRecentlyUsed(t *testing.T) {
	for range 20 {
		c := &clock{t: time.Unix(1000, 0)}
		table := newTable(c, 'a', Shards) // one entry per shard
		now := c.t.UnixNano()
		peer := Shard{}
		for i := range uint64(8) {
			peer[i*Shards] = Entry{Revision: "v1", AssignedAt: now - int64(time.Second), Replica: 'b', UsedAt: now - int64(i)*int64(time.Second)}
		}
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
		if _, ok := table.Lookup(nil, 0); !ok {
			t.Fatal("a shard with room for one adopted a less recently used peer entry, not the latest")
		}
	}
}

// blockingStore is a sharedStore whose GetOrSet waits for release, then
// fails with fail when it is set.
type blockingStore struct {
	*sharedStore
	entered chan struct{}
	release chan struct{}
	opened  sync.Once
	fail    error
}

// open releases every GetOrSet call, once.
func (s *blockingStore) open() { s.opened.Do(func() { close(s.release) }) }

func newBlockingStore(fail error) *blockingStore {
	return &blockingStore{sharedStore: newSharedStore(), entered: make(chan struct{}, 1), release: make(chan struct{}), fail: fail}
}

func (s *blockingStore) GetOrSet(ctx context.Context, key fwkdl.StateKey, id string, candidate any) (any, bool, error) {
	s.entered <- struct{}{}
	<-s.release
	if s.fail != nil {
		return nil, false, s.fail
	}
	return s.sharedStore.GetOrSet(ctx, key, id, candidate)
}

func TestANegativeMaxSessionsHoldsNothing(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', -Shards)
	syncer := &recordingSyncer{LocalSyncer: local.NewLocalSyncer("l", "a"), peer: func(fwkdl.CrossReplicaSpec, string) any { return livePeer(c.t, 7) }}
	if err := table.Publish(context.Background(), syncer); err != nil {
		t.Fatal(err)
	}
	if _, _, err := table.Assign(context.Background(), nil, 9, always, pick("v1")); !errors.Is(err, ErrFull) || table.Len() != 0 {
		t.Fatalf("a table with negative MaxSessions returned %v and holds %d entries, want ErrFull and none", err, table.Len())
	}
}
