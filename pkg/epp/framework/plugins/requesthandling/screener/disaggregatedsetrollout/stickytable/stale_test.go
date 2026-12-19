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
	"sync"
	"testing"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/local"
)

// lockedClock is a clock that goroutines can read while the test advances it.
type lockedClock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *lockedClock) now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

func (c *lockedClock) advance(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.t = c.t.Add(d)
}

// shortTable returns a table whose entries expire 100ms after their last use.
func shortTable(c interface{ now() time.Time }) *Table {
	return New(Config{StateKey: "test", Replica: 'a', IdleTTL: 100 * time.Millisecond, MaxSessions: 1024, Timeout: time.Second, Now: c.now})
}

func TestASlowGetOrSetStoresTheAssignmentAsUsedWhenItReturns(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := shortTable(c)
	store := newSharedStore()
	store.onGetOrSet = func() { c.advance(200 * time.Millisecond) }
	if rev, _, err := table.Assign(context.Background(), store, 7, always, pick("v1")); rev != "v1" || err != nil {
		t.Fatalf("the first assignment returned %q %v, want v1", rev, err)
	}
	if entry, ok := table.Lookup(nil, 7); !ok || entry.Revision != "v1" {
		t.Fatalf("right after Assign returned v1 the table has %+v %v, want v1 live", entry, ok)
	}
}

func TestReusingAnotherReplicasFirstAssignmentCountsAsAUse(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	store := newSharedStore()
	a, b := newTable(c, 'a', 1024), newTable(c, 'b', 1024) // IdleTTL is 1m
	ctx := context.Background()
	assignV1Through(t, a, store, 7)
	c.advance(50 * time.Second)
	if rev, reused, err := b.Assign(ctx, store, 7, always, pick("v2")); rev != "v1" || !reused || err != nil {
		t.Fatalf("b's first request returned %q reused=%v %v, want a's v1 reused", rev, reused, err)
	}
	// a's assignment would expire 60s after it was made, and b used it at 50s.
	c.advance(30 * time.Second)
	if entry, ok := b.Lookup(nil, 7); !ok || entry.Revision != "v1" {
		t.Fatalf("30s after b reused v1 b has %+v %v, want v1 live", entry, ok)
	}
}

func TestASlowReuseOfAnotherReplicasFirstAssignmentCountsAsAUseWhenItReturns(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	store := newSharedStore()
	a, b := newTable(c, 'a', 1024), newTable(c, 'b', 1024) // IdleTTL is 1m
	assignV1Through(t, a, store, 7)
	c.advance(10 * time.Second)
	store.onGetOrSet = func() { c.advance(40 * time.Second) }
	if rev, reused, err := b.Assign(context.Background(), store, 7, always, pick("v2")); rev != "v1" || !reused || err != nil {
		t.Fatalf("b's first request returned %q reused=%v %v, want a's v1 reused", rev, reused, err)
	}
	// GetOrSet returned at 50s, so b's use keeps v1 live past 70s.
	c.advance(30 * time.Second)
	if entry, ok := b.Lookup(nil, 7); !ok || entry.Revision != "v1" {
		t.Fatalf("30s after b's GetOrSet returned b has %+v %v, want v1 live", entry, ok)
	}
}

func TestAFirstAssignmentOlderThanIdleTTLWhenGetOrSetReturnsIsNotReused(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	store := newSharedStore()
	a, b := newTable(c, 'a', 1024), newTable(c, 'b', 1024) // IdleTTL is 1m
	assignV1Through(t, a, store, 7)
	c.advance(50 * time.Second)
	// a's assignment is 70s old when b's GetOrSet returns.
	store.onGetOrSet = func() { c.advance(20 * time.Second) }
	rev, reused, err := b.Assign(context.Background(), store, 7, always, pick("v2"))
	if rev != "v2" || reused || err != nil {
		t.Fatalf("b's first request returned %q reused=%v %v, want its own v2", rev, reused, err)
	}
	if entry, _ := b.Lookup(nil, 7); entry.Generation != 1 {
		t.Fatalf("b stores %+v, want a re-pick one generation above a's assignment", entry)
	}
}

func TestAdoptionUsesTheTimeItTakesTheShardsLock(t *testing.T) {
	c := &lockedClock{t: time.Unix(1000, 0)}
	table := New(Config{StateKey: "test", Replica: 'a', IdleTTL: time.Minute, MaxSessions: 1024, Timeout: time.Second, Now: c.now})
	ctx := context.Background()
	now := c.now().UnixNano()
	syncer := peerSyncer{
		LocalSyncer: local.NewLocalSyncer("l", "a"),
		peer:        Shard{7: {Revision: "v1", AssignedAt: now, Replica: 'b', UsedAt: now}},
	}
	// A decision on key 71, in shard 7 too, holds the shard while the publish
	// waits, and 2m pass, so the peer entry of key 7 expires.
	done := make(chan struct{})
	slowPick := func() string {
		go func() {
			defer close(done)
			_ = table.Publish(ctx, syncer)
		}()
		waitForAPublishToWait(t, done)
		c.advance(2 * time.Minute)
		return "v2"
	}
	if _, _, err := table.Assign(ctx, nil, Shards+7, always, slowPick); err != nil {
		t.Fatal(err)
	}
	<-done
	if entry, ok := table.Spec().Read(ShardID(7)).(Shard)[7]; ok {
		t.Fatalf("the publish adopted %+v, a peer entry that expired while it waited for the shard", entry)
	}
	if entry, ok := table.Lookup(nil, Shards+7); !ok || entry.Revision != "v2" {
		t.Fatalf("the request's own assignment is %+v %v after its slow pick, want v2 live", entry, ok)
	}
}

// assignV1Through assigns key through syncer with a pick of v1 and fails the
// test unless it gets v1.
func assignV1Through(t *testing.T, table *Table, syncer fwkdl.CrossReplicaSyncer, key uint64) {
	t.Helper()
	if rev, _, err := table.Assign(context.Background(), syncer, key, always, pick("v1")); rev != "v1" || err != nil {
		t.Fatalf("assigning %d returned %q %v, want v1", key, rev, err)
	}
}

// slowPick returns a pick of revision that takes d of the table's clock.
func slowPick(c *clock, d time.Duration, revision string) func() string {
	return func() string {
		c.advance(d)
		return revision
	}
}

func TestASlowPickStoresTheAssignmentAsUsedWhenItReturns(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := shortTable(c) // IdleTTL is 100ms
	if rev, _, err := table.Assign(context.Background(), nil, 7, always, slowPick(c, 200*time.Millisecond, "v1")); rev != "v1" || err != nil {
		t.Fatalf("the slow pick returned %q %v, want v1", rev, err)
	}
	if entry, ok := table.Lookup(nil, 7); !ok || entry.Revision != "v1" {
		t.Fatalf("right after Assign returned v1 the table has %+v %v, want v1 live", entry, ok)
	}
}

func TestASlowCoverageCheckStoresTheUseWhenItReturns(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := shortTable(c) // IdleTTL is 100ms
	mustAssign(t, table, 7, always, pick("v1"))
	slowCovered := func(string) bool {
		c.advance(150 * time.Millisecond)
		return true
	}
	// The entry is 50ms idle when the request reads it and 200ms when the
	// check returns.
	c.advance(50 * time.Millisecond)
	if rev, reused, err := table.Assign(context.Background(), nil, 7, slowCovered, pick("v2")); rev != "v1" || !reused || err != nil {
		t.Fatalf("the request returned %q reused=%v %v, want v1 reused", rev, reused, err)
	}
	if entry, ok := table.Lookup(nil, 7); !ok || entry.Revision != "v1" {
		t.Fatalf("right after Assign reused v1 the table has %+v %v, want v1 live", entry, ok)
	}
}

func TestASlowSecondPickInSettleStoresTheRepickAsUsedWhenItReturns(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := shortTable(c) // IdleTTL is 100ms
	store := newSharedStore()
	ctx := context.Background()
	// While GetOrSet runs, a publish adopts a peer's generation 5 on v3,
	// which is not covered.
	store.onGetOrSet = func() {
		store.setPeer(Shard{7: {Revision: "v3", Generation: 5, AssignedAt: c.t.UnixNano(), Replica: 'b', UsedAt: c.t.UnixNano()}})
		_ = table.Publish(ctx, store)
	}
	picks := 0
	pickV2 := func() string {
		picks++
		if picks == 2 {
			c.advance(200 * time.Millisecond)
		}
		return "v2"
	}
	if rev, _, err := table.Assign(ctx, store, 7, except("v3"), pickV2); rev != "v2" || err != nil {
		t.Fatalf("the re-pick returned %q %v, want v2", rev, err)
	}
	if entry, ok := table.Lookup(nil, 7); !ok || entry.Revision != "v2" || entry.Generation != 6 {
		t.Fatalf("right after the re-pick the table has %+v %v, want v2 at generation 6 live", entry, ok)
	}
}

func TestASlowCoverageCheckInSettleStoresTheUseWhenItReturns(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := shortTable(c) // IdleTTL is 100ms
	store := newSharedStore()
	ctx := context.Background()
	slow := false
	covered := func(string) bool {
		if slow {
			c.advance(150 * time.Millisecond)
		}
		return true
	}
	// While GetOrSet runs, another request stores v1, and 50ms pass.
	store.onGetOrSet = func() {
		mustAssign(t, table, 7, always, pick("v1"))
		c.advance(50 * time.Millisecond)
		slow = true
	}
	if rev, _, _ := table.Assign(ctx, store, 7, covered, pick("v2")); rev != "v1" {
		t.Fatalf("the request returned %q, want the v1 stored during GetOrSet", rev)
	}
	if entry, ok := table.Lookup(nil, 7); !ok || entry.Revision != "v1" {
		t.Fatalf("right after the request reused v1 the table has %+v %v, want v1 live", entry, ok)
	}
}

func TestASlowCoverageCheckOfANewAssignmentStoresTheUseWhenItReturns(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := shortTable(c) // IdleTTL is 100ms
	slowCovered := func(string) bool {
		c.advance(150 * time.Millisecond)
		return true
	}
	// The key is new, so the only coverage check runs after GetOrSet.
	if rev, _, err := table.Assign(context.Background(), newSharedStore(), 7, slowCovered, pick("v1")); rev != "v1" || err != nil {
		t.Fatalf("the request returned %q %v, want v1", rev, err)
	}
	if entry, ok := table.Lookup(nil, 7); !ok || entry.Revision != "v1" {
		t.Fatalf("right after Assign returned v1 the table has %+v %v, want v1 live", entry, ok)
	}
}

func TestASlowGetOrSetLeavesTheAssignmentLiveWhileItsCoverageIsChecked(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := shortTable(c) // IdleTTL is 100ms
	store := newSharedStore()
	store.onGetOrSet = func() { c.advance(150 * time.Millisecond) }
	// A publish or lookup during the coverage check sees what was stored.
	var during Entry
	var live bool
	covered := func(string) bool {
		during, live = table.Lookup(nil, 7)
		return true
	}
	if rev, _, err := table.Assign(context.Background(), store, 7, covered, pick("v1")); rev != "v1" || err != nil {
		t.Fatalf("the request returned %q %v, want v1", rev, err)
	}
	if !live || during.Revision != "v1" {
		t.Fatalf("during the coverage check after the slow GetOrSet the table had %+v %v, want v1 live", during, live)
	}
}

func TestReusingAPeerAssignmentKeepsAUseAheadOfTheLocalClock(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024) // IdleTTL is 1m
	// The peer's clock is 30s ahead, and its entry has not been adopted.
	ahead := c.t.Add(30 * time.Second).UnixNano()
	syncer := peerSyncer{
		LocalSyncer: local.NewLocalSyncer("l", "a"),
		peer:        Shard{7: {Revision: "v1", AssignedAt: c.t.UnixNano(), Replica: 'b', UsedAt: ahead}},
	}
	if rev, reused, err := table.Assign(context.Background(), syncer, 7, always, pick("v2")); rev != "v1" || !reused || err != nil {
		t.Fatalf("the request returned %q reused=%v %v, want the peer's v1 reused", rev, reused, err)
	}
	if entry, _ := table.Lookup(nil, 7); entry.UsedAt != ahead {
		t.Fatalf("the reused entry was last used at %d, want the peer's later use %d", entry.UsedAt, ahead)
	}
}

func TestReusingACoordinatedAssignmentKeepsAUseAheadOfTheLocalClock(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	store := newSharedStore()
	a, b := newTable(c, 'a', 1024), newTable(c, 'b', 1024)
	ctx := context.Background()
	// b's clock is 30s ahead of a's.
	c.advance(30 * time.Second)
	if rev, _, err := b.Assign(ctx, store, 7, always, pick("v1")); rev != "v1" || err != nil {
		t.Fatalf("b assigned %q %v", rev, err)
	}
	ahead := c.t.UnixNano()
	c.advance(-30 * time.Second)
	if rev, reused, err := a.Assign(ctx, store, 7, always, pick("v2")); rev != "v1" || !reused || err != nil {
		t.Fatalf("a returned %q reused=%v %v, want b's v1 reused", rev, reused, err)
	}
	if entry, _ := a.Lookup(nil, 7); entry.UsedAt != ahead {
		t.Fatalf("a's entry was last used at %d, want b's later use %d", entry.UsedAt, ahead)
	}
}
