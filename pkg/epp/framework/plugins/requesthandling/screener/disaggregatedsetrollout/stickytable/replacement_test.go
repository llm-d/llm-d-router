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
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

func TestReplicasThatRejectTheSameCoordinatedAssignmentAgreeOnItsReplacement(t *testing.T) {
	for _, tc := range []struct {
		name    string
		idle    time.Duration
		covered func(string) bool
	}{
		// The coordination entry outlives the idle TTL, as redis-syncer's 180s
		// does a 1m idle TTL.
		{name: "expired", idle: 70 * time.Second, covered: always},
		{name: "uncovered", covered: except("v1")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := &clock{t: time.Unix(1000, 0)}
			store := newSharedStore()
			a, b, d := newTable(c, 'a', 1024), newTable(c, 'b', 1024), newTable(c, 'd', 1024)
			assignV1Through(t, a, store, 7)
			c.advance(tc.idle)
			ctx := context.Background()
			revB, _, errB := b.Assign(ctx, store, 7, tc.covered, pick("v2"))
			revD, reusedD, errD := d.Assign(ctx, store, 7, tc.covered, pick("v3"))
			if errB != nil || errD != nil || revB != "v2" || revD != revB || !reusedD {
				t.Fatalf("b returned %q %v and d returned %q reused=%v %v, want both on b's v2", revB, errB, revD, reusedD, errD)
			}
			if entry, _ := d.Lookup(nil, 7); entry.Revision != "v2" || entry.Generation != 1 || entry.Replica != 'b' {
				t.Fatalf("d stores %+v, want b's v2 one generation above a's v1", entry)
			}
		})
	}
}

func TestAnExpiredReplacementIsReplacedInTurn(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	store := newSharedStore()
	a, b, d, e := newTable(c, 'a', 1024), newTable(c, 'b', 1024), newTable(c, 'd', 1024), newTable(c, 'e', 1024)
	assignV1Through(t, a, store, 7)
	c.advance(70 * time.Second)
	ctx := context.Background()
	if rev, _, err := b.Assign(ctx, store, 7, always, pick("v2")); rev != "v2" || err != nil {
		t.Fatalf("b returned %q %v, want its own v2", rev, err)
	}
	// Both coordination entries are kept while the session idles past them.
	c.advance(70 * time.Second)
	revD, _, errD := d.Assign(ctx, store, 7, always, pick("v3"))
	revE, reusedE, errE := e.Assign(ctx, store, 7, always, pick("v4"))
	if errD != nil || errE != nil || revD != "v3" || revE != revD || !reusedE {
		t.Fatalf("d returned %q %v and e returned %q reused=%v %v, want both on d's v3", revD, errD, revE, reusedE, errE)
	}
	if entry, _ := e.Lookup(nil, 7); entry.Revision != "v3" || entry.Generation != 2 {
		t.Fatalf("e stores %+v, want d's v3 one generation above b's v2", entry)
	}
}

// replacementStore is a sharedStore that records the coordination names it
// gets.
// first, when set, answers the key's first name, and replacement, when set,
// answers every replacement name, in place of the store.
type replacementStore struct {
	*sharedStore
	mu          sync.Mutex
	names       []string
	first       func(ctx context.Context) (any, bool, error)
	replacement func(ctx context.Context) (any, bool, error)
}

func (s *replacementStore) GetOrSet(ctx context.Context, key fwkdl.StateKey, id string, candidate any) (any, bool, error) {
	s.mu.Lock()
	s.names = append(s.names, id)
	s.mu.Unlock()
	switch {
	case !strings.Contains(id, "/") && s.first != nil:
		return s.first(ctx)
	case strings.Contains(id, "/") && s.replacement != nil:
		return s.replacement(ctx)
	}
	return s.sharedStore.GetOrSet(ctx, key, id, candidate)
}

func TestAFailedReplacementKeepsTheLocalPick(t *testing.T) {
	errDown := errors.New("store unavailable")
	for _, tc := range []struct {
		name        string
		replacement func(ctx context.Context) (any, bool, error)
		elapsed     time.Duration
		want        error
	}{
		{name: "error", replacement: func(context.Context) (any, bool, error) { return nil, false, errDown }, want: errDown},
		{name: "foreign_value", replacement: func(context.Context) (any, bool, error) { return "v9", true, nil }},
		// The first call and the replacement share the 1s Timeout.
		{name: "timeout", elapsed: time.Second, want: context.DeadlineExceeded, replacement: func(ctx context.Context) (any, bool, error) {
			<-ctx.Done()
			return nil, false, ctx.Err()
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				c := &clock{t: time.Unix(1000, 0)}
				a, b := newTable(c, 'a', 1024), newTable(c, 'b', 1024)
				store := &replacementStore{sharedStore: newSharedStore(), replacement: tc.replacement}
				assignV1Through(t, a, store.sharedStore, 7)
				c.advance(70 * time.Second)
				// The first call takes half the Timeout.
				store.onGetOrSet = func() { time.Sleep(tc.elapsed / 2) }
				start := time.Now()
				rev, reused, err := b.Assign(context.Background(), store, 7, always, pick("v2"))
				if rev != "v2" || reused || err == nil || (tc.want != nil && !errors.Is(err, tc.want)) {
					t.Fatalf("Assign = %q reused=%v %v, want the local v2 and the replacement's failure", rev, reused, err)
				}
				if elapsed := time.Since(start); elapsed != tc.elapsed {
					t.Fatalf("Assign took %s, want %s", elapsed, tc.elapsed)
				}
				if entry, _ := b.Lookup(nil, 7); entry.Revision != "v2" || entry.Generation != 1 {
					t.Fatalf("b stores %+v, want its v2 one generation above a's v1", entry)
				}
				if len(store.names) != 2 || !strings.HasPrefix(store.names[1], "7/") {
					t.Fatalf("GetOrSet names %q, want the key's and then its replacement's", store.names)
				}
			})
		})
	}
}

func TestAReplacementIsCoordinatedUnderANameOfTheRejectedAssignment(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	ctx := context.Background()
	// replacementName returns the name b coordinates its replacement under
	// when the store holds rejected as key's first assignment.
	replacementName := func(t *testing.T, key uint64, rejected Entry) string {
		t.Helper()
		store := &replacementStore{sharedStore: newSharedStore()}
		first := strconv.FormatUint(key, 16)
		if _, _, err := store.LocalSyncer.GetOrSet(ctx, "test:first", first, rejected); err != nil {
			t.Fatal(err)
		}
		if rev, _, err := newTable(c, 'b', 1024).Assign(ctx, store, key, always, pick("v2")); rev != "v2" || err != nil {
			t.Fatalf("Assign = %q %v, want the replacement v2", rev, err)
		}
		if len(store.names) != 2 || store.names[0] != first || !strings.HasPrefix(store.names[1], first+"/") {
			t.Fatalf("GetOrSet names %q, want %q and then a name under it", store.names, first)
		}
		return store.names[1]
	}
	// Each assignment is rejected for its generation.
	base := Entry{Revision: "v1", Generation: 1, AssignedAt: 5, Replica: 'a'}
	names := map[string]bool{replacementName(t, 7, base): true}
	for _, other := range []Entry{
		{Revision: "v3", Generation: 1, AssignedAt: 5, Replica: 'a'},
		{Revision: "v1", Generation: 2, AssignedAt: 5, Replica: 'a'},
		{Revision: "v1", Generation: 1, AssignedAt: 6, Replica: 'a'},
		{Revision: "v1", Generation: 1, AssignedAt: 5, Replica: 'c'},
	} {
		names[replacementName(t, 7, other)] = true
	}
	names[replacementName(t, 8, base)] = true
	if len(names) != 6 {
		t.Fatalf("got %d distinct names for 6 rejected assignments: %v", len(names), names)
	}
	// A use does not change which assignment was rejected, so replicas that
	// saw different uses agree.
	used := base
	used.UsedAt = 9
	if a, b := replacementName(t, 7, base), replacementName(t, 7, used); a != b {
		t.Fatalf("the same assignment after a use got the name %q, want %q", b, a)
	}
}

func TestReplicasThatRepickTheSameHeldAssignmentAgreeOnItsReplacement(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	store := newSharedStore()
	a, b := newTable(c, 'a', 1024), newTable(c, 'b', 1024)
	ctx := context.Background()
	assignV1Through(t, a, store, 7)
	// b holds a's v1 too.
	exchange(t, store, 7, a, b)
	store.setPeer(nil)
	// v1 loses coverage, and each replica picks a different replacement.
	revA, _, errA := a.Assign(ctx, store, 7, except("v1"), pick("v2"))
	revB, reusedB, errB := b.Assign(ctx, store, 7, except("v1"), pick("v3"))
	if errA != nil || errB != nil || revA != "v2" || revB != revA || !reusedB {
		t.Fatalf("a re-picked %q %v and b re-picked %q reused=%v %v, want both on a's v2", revA, errA, revB, reusedB, errB)
	}
	for name, table := range map[string]*Table{"a": a, "b": b} {
		if entry, _ := table.Lookup(nil, 7); entry.Revision != "v2" || entry.Generation != 1 || entry.Replica != 'a' {
			t.Fatalf("%s stores %+v, want a's v2 one generation above v1", name, entry)
		}
	}
}

func TestAFailedRepickCoordinationKeepsTheLocalPick(t *testing.T) {
	errDown := errors.New("store unavailable")
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	store := &replacementStore{sharedStore: newSharedStore(), replacement: func(context.Context) (any, bool, error) { return nil, false, errDown }}
	assignV1Through(t, table, store.sharedStore, 7)
	rev, reused, err := table.Assign(context.Background(), store, 7, except("v1"), pick("v2"))
	if rev != "v2" || reused || !errors.Is(err, errDown) {
		t.Fatalf("Assign = %q reused=%v %v, want the local v2 and the failure", rev, reused, err)
	}
	if entry, _ := table.Lookup(nil, 7); entry.Revision != "v2" || entry.Generation != 1 {
		t.Fatalf("the table stores %+v, want v2 one generation above v1", entry)
	}
	if len(store.names) != 1 || !strings.HasPrefix(store.names[0], "7/") {
		t.Fatalf("GetOrSet names %q, want the re-pick's replacement name only", store.names)
	}
}

func TestARepickOfAPeersAssignmentOutranksAnOlderLocalOne(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	store := newSharedStore()
	assignV1Through(t, table, store, 7)
	c.advance(time.Second)
	// A peer has re-picked the session to v2, and this table has not adopted
	// it yet, so it still holds v1.
	at := c.t.UnixNano()
	store.setPeer(Shard{7: {Revision: "v2", Generation: 1, AssignedAt: at, Replica: 'b', UsedAt: at}})
	// v2 has lost coverage, and v1 is covered.
	rev, _, err := table.Assign(context.Background(), store, 7, except("v2"), pick("v3"))
	if rev != "v3" || err != nil {
		t.Fatalf("Assign = %q %v, want the coordinated re-pick v3", rev, err)
	}
	if entry, _ := table.Lookup(nil, 7); entry.Revision != "v3" || entry.Generation != 2 {
		t.Fatalf("the table stores %+v, want v3 one generation above the peer's v2", entry)
	}
	// Another replica that re-picks the same assignment gets the same one.
	other := newTable(c, 'd', 1024)
	if rev, _, err := other.Assign(context.Background(), store, 7, except("v2"), pick("v1")); rev != "v3" || err != nil {
		t.Fatalf("another replica got %q %v, want v3", rev, err)
	}
}

func TestAHeldAssignmentCoveredAgainDuringItsRepickIsKept(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	store := newSharedStore()
	assignV1Through(t, table, store, 7)
	// v1 is covered again by the time GetOrSet returns.
	var back atomic.Bool
	store.onGetOrSet = func() { back.Store(true) }
	covered := func(revision string) bool { return revision != "v1" || back.Load() }
	rev, reused, err := table.Assign(context.Background(), store, 7, covered, pick("v2"))
	if rev != "v1" || !reused || err != nil {
		t.Fatalf("Assign = %q reused=%v %v, want the held v1", rev, reused, err)
	}
}

func TestARepickOfARejectedFirstAssignmentOutranksALaterAdoptedOne(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	store := &replacementStore{sharedStore: newSharedStore()}
	at := c.t.UnixNano()
	c.advance(time.Second)
	store.first = func(ctx context.Context) (any, bool, error) {
		// While GetOrSet runs, a publish adopts v3, assigned after the v1 that
		// GetOrSet returns, so v3 loses to v1 on every replica that has both.
		store.setPeer(Shard{7: {Revision: "v3", AssignedAt: at + 1, Replica: 'd', UsedAt: at + 1}})
		if err := table.Publish(ctx, store); err != nil {
			return nil, false, err
		}
		return Entry{Revision: "v1", AssignedAt: at, Replica: 'b', UsedAt: at}, true, nil
	}
	rev, _, err := table.Assign(context.Background(), store, 7, except("v1"), pick("v2"))
	if rev != "v2" || err != nil {
		t.Fatalf("Assign = %q %v, want the coordinated replacement v2 of v1", rev, err)
	}
	if entry, _ := table.Lookup(nil, 7); entry.Revision != "v2" || entry.Generation != 1 {
		t.Fatalf("the table stores %+v, want v2 one generation above v1", entry)
	}
}

// adoptDuring makes the first GetOrSet of store return the assignment first,
// after table has adopted adopted from a peer.
func adoptDuring(t *testing.T, table *Table, store *replacementStore, first, adopted Entry) {
	t.Helper()
	store.first = func(ctx context.Context) (any, bool, error) {
		store.setPeer(Shard{7: adopted})
		if err := table.Publish(ctx, store); err != nil {
			t.Errorf("adopting during GetOrSet: %v", err)
		}
		return first, true, nil
	}
}

func TestAnExpiredFirstAssignmentDoesNotOutrankALiveAdoptedOne(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	store := &replacementStore{sharedStore: newSharedStore()}
	old := c.t.UnixNano()
	// The coordination entry outlives the idle TTL.
	c.advance(70 * time.Second)
	at := c.t.UnixNano()
	adoptDuring(t, table, store,
		Entry{Revision: "v1", AssignedAt: old, Replica: 'b', UsedAt: old},
		Entry{Revision: "v3", AssignedAt: at, Replica: 'd', UsedAt: at})
	rev, reused, err := table.Assign(context.Background(), store, 7, always, pick("v2"))
	if rev != "v3" || !reused || err != nil {
		t.Fatalf("Assign = %q reused=%v %v, want the live adopted v3", rev, reused, err)
	}
	if entry, _ := table.Lookup(nil, 7); entry.Revision != "v3" || entry.Generation != 0 {
		t.Fatalf("the table stores %+v, want the live adopted v3", entry)
	}
}

func TestACoordinatedReplacementOutranksAnOlderAdoptedAssignment(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	store := &replacementStore{sharedStore: newSharedStore()}
	old := c.t.UnixNano()
	c.advance(70 * time.Second)
	at := c.t.UnixNano()
	adoptDuring(t, table, store,
		Entry{Revision: "v1", AssignedAt: old, Replica: 'b', UsedAt: old},
		Entry{Revision: "v3", AssignedAt: at, Replica: 'd', UsedAt: at})
	// Another replica has already replaced the expired v1 with v2.
	store.replacement = func(context.Context) (any, bool, error) {
		return Entry{Revision: "v2", Generation: 1, AssignedAt: at, Replica: 'b', UsedAt: at}, true, nil
	}
	rev, _, err := table.Assign(context.Background(), store, 7, always, pick("v4"))
	if rev != "v2" || err != nil {
		t.Fatalf("Assign = %q %v, want v2, which every replica merges to", rev, err)
	}
}
