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

// How replicas agree on one assignment through GetOrSet.

import (
	"context"
	"errors"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"
)

var errDown = errors.New("store unavailable")

func TestAFirstAssignmentIsSharedThroughGetOrSet(t *testing.T) {
	c := newClock()
	store := newFakeSyncer()
	a, b := newTable(c.now, 1, 1024), newTable(c.now, 2, 1024)
	if reused := mustAssign(t, a, store, 7, always, "v1", "v1"); reused {
		t.Fatal("a's own first assignment was reported as reused")
	}
	c.advance(50 * time.Second)
	if reused := mustAssign(t, b, store, 7, always, "v2", "v1"); !reused {
		t.Fatal("another replica's assignment was not reported as reused")
	}
	// b used the session 50s after a assigned it, so it is live 100s after.
	c.advance(50 * time.Second)
	wantStored(t, b, 7, "v1", 0)
}

// TestReplicasAgreeOnAReplacement has two replicas replace the same
// assignment, each with a pick of its own.
func TestReplicasAgreeOnAReplacement(t *testing.T) {
	for _, tc := range []struct {
		name string
		idle time.Duration
		// held gives both replicas v1 before they replace it.
		// Otherwise they find it through GetOrSet.
		held    bool
		covered func(string) bool
	}{
		{name: "expired", idle: 70 * time.Second, covered: always},
		{name: "uncovered", covered: except("v1")},
		{name: "uncovered_and_held", held: true, covered: except("v1")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := newClock()
			store := newFakeSyncer()
			mustAssign(t, newTable(c.now, 1, 1024), store, 7, always, "v1", "v1")
			a, b := newTable(c.now, 2, 1024), newTable(c.now, 3, 1024)
			if tc.held {
				mustAssign(t, a, store, 7, always, "v2", "v1")
				mustAssign(t, b, store, 7, always, "v3", "v1")
			}
			c.advance(tc.idle)
			mustAssign(t, a, store, 7, tc.covered, "v2", "v2")
			if reused := mustAssign(t, b, store, 7, tc.covered, "v3", "v2"); !reused {
				t.Fatal("the other replica's replacement was not reported as reused")
			}
			wantStored(t, a, 7, "v2", 1)
			wantStored(t, b, 7, "v2", 1)
		})
	}
}

// TestDifferentAssignmentsAreReplacedSeparately checks that a replacement is
// found only by replicas that replace the same assignment.
func TestDifferentAssignmentsAreReplacedSeparately(t *testing.T) {
	c := newClock()
	base := madeAt(c.t, "v1", 1, 1)
	names := map[string]bool{}
	for _, replaced := range []Entry{
		base,
		madeAt(c.t, "v3", 1, 1),
		madeAt(c.t, "v1", 2, 1),
		madeAt(c.t.Add(1), "v1", 1, 1),
		madeAt(c.t, "v1", 1, 2),
		// A later use does not make it another assignment.
		{Revision: "v1", Generation: 1, AssignedAt: base.AssignedAt, Replica: 1, UsedAt: base.UsedAt + 9},
	} {
		store := newFakeSyncer()
		store.setPeer(Shard{7: replaced})
		mustAssign(t, newTable(c.now, 9, 1024), store, 7, except(replaced.Revision), "v2", "v2")
		names[strings.Join(store.names, " ")] = true
	}
	if len(names) != 5 {
		t.Fatalf("5 assignments were replaced under %d names: %v", len(names), names)
	}
}

// TestAnAssignmentAdoptedDuringGetOrSet checks which assignment is served
// when a publish adopts v3 while GetOrSet returns v1 or fails.
func TestAnAssignmentAdoptedDuringGetOrSet(t *testing.T) {
	c := newClock()
	old := c.t
	c.advance(70 * time.Second)
	for _, tc := range []struct {
		name            string
		public, adopted Entry
		fail            error
		covered         func(string) bool
		want            string
		generation      uint64
		// calls is how many names GetOrSet gets.
		calls int
	}{
		// A replica that has not received v3 reads v1, so v1 is kept.
		{name: "ranks_below", public: madeAt(c.t, "v1", 0, 2), adopted: madeAt(c.t.Add(1), "v3", 0, 3), covered: always, want: "v1", calls: 1},
		{name: "ranks_above", public: madeAt(c.t, "v1", 0, 2), adopted: madeAt(c.t, "v3", 1, 3), covered: always, want: "v3", generation: 1, calls: 1},
		{name: "ranks_above_uncovered", public: madeAt(c.t, "v1", 0, 2), adopted: madeAt(c.t, "v3", 5, 3), covered: except("v3"), want: "v2", generation: 6, calls: 2},
		{name: "ranks_below_uncovered_public", public: madeAt(c.t, "v1", 0, 2), adopted: madeAt(c.t.Add(1), "v3", 0, 3), covered: except("v1"), want: "v2", generation: 1, calls: 2},
		// Another replica would serve a replacement of the expired v1, so none
		// is made while a live assignment is known.
		{name: "public_expired", public: madeAt(old, "v1", 0, 2), adopted: madeAt(c.t, "v3", 0, 3), covered: always, want: "v3", calls: 1},
		{name: "get_or_set_failed", fail: errDown, adopted: madeAt(c.t, "v3", 0, 3), covered: always, want: "v3", calls: 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			table := newTable(c.now, 1, 1024)
			store := newFakeSyncer()
			if tc.public != (Entry{}) {
				if _, _, err := store.LocalSyncer.GetOrSet(context.Background(), table.coordKey, "7", tc.public); err != nil {
					t.Fatal(err)
				}
			}
			store.during = func(context.Context) error {
				store.setPeer(Shard{7: tc.adopted})
				mustPublish(t, table, store)
				return tc.fail
			}
			revision, _, err := table.Assign(context.Background(), store, 7, tc.covered, pick("v2"))
			if revision != tc.want || !errors.Is(err, tc.fail) || len(store.names) != tc.calls {
				t.Fatalf("got %q %v after the calls %q, want %s, %v and %d calls", revision, err, store.names, tc.want, tc.fail, tc.calls)
			}
			wantStored(t, table, 7, tc.want, tc.generation)
		})
	}
}

// TestARepickOutranksALateCopyOfWhatItReplaced checks that a re-pick is not
// undone by a peer that still sends the assignment it replaced.
func TestARepickOutranksALateCopyOfWhatItReplaced(t *testing.T) {
	for _, fail := range []error{nil, errDown} {
		c := newClock()
		table := newTable(c.now, 1, 1024)
		store := newFakeSyncer()
		replaced := madeAt(c.t, "v1", 3, 2)
		store.setPeer(Shard{7: replaced})
		// The peer's copy leaves the snapshot during the call and comes back
		// with a later use.
		store.during = func(context.Context) error {
			store.setPeer(nil)
			return fail
		}
		if revision, _, err := table.Assign(context.Background(), store, 7, except("v1"), pick("v2")); revision != "v2" || !errors.Is(err, fail) {
			t.Fatalf("got %q %v, want the re-pick v2 and %v", revision, err, fail)
		}
		c.advance(time.Second)
		replaced.UsedAt = c.t.UnixNano()
		store.setPeer(Shard{7: replaced})
		mustAssign(t, table, store, 7, always, "v1", "v2")
		mustPublish(t, table, store)
		wantStored(t, table, 7, "v2", 4)
	}
}

// TestAFailedGetOrSetKeepsTheLocalPick covers a first assignment and a
// replacement, whose two calls share one Timeout of 1s.
func TestAFailedGetOrSetKeepsTheLocalPick(t *testing.T) {
	hang := func(ctx context.Context) error {
		<-ctx.Done()
		return ctx.Err()
	}
	for _, tc := range []struct {
		name string
		// replaces has the store hold an uncovered v1 already.
		replaces bool
		last     func(context.Context) error
		cancelAt time.Duration
		elapsed  time.Duration
		want     error
	}{
		{name: "error", last: func(context.Context) error { return errDown }, want: errDown},
		{name: "timeout", last: hang, elapsed: time.Second, want: context.DeadlineExceeded},
		{name: "cancel", last: hang, cancelAt: 100 * time.Millisecond, elapsed: 100 * time.Millisecond, want: context.Canceled},
		{name: "replacement_error", replaces: true, last: func(context.Context) error { return errDown }, elapsed: 400 * time.Millisecond, want: errDown},
		{name: "replacement_timeout", replaces: true, last: hang, elapsed: time.Second, want: context.DeadlineExceeded},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				table := newTable(time.Now, 1, 1024)
				store := newFakeSyncer()
				generation := uint64(0)
				if tc.replaces {
					mustAssign(t, newTable(time.Now, 2, 1024), store, 7, always, "v1", "v1")
					store.names, generation = nil, 1
				}
				store.during = func(ctx context.Context) error {
					if tc.replaces && len(store.names) == 1 {
						time.Sleep(400 * time.Millisecond)
						return nil
					}
					return tc.last(ctx)
				}
				ctx, cancel := context.WithCancel(context.Background())
				defer cancel()
				if tc.cancelAt > 0 {
					time.AfterFunc(tc.cancelAt, cancel)
				}
				start := time.Now()
				revision, reused, err := table.Assign(ctx, store, 7, except("v1"), pick("v2"))
				if revision != "v2" || reused || !errors.Is(err, tc.want) || time.Since(start) != tc.elapsed {
					t.Fatalf("got %q reused=%v %v after %s, want the local v2 and %v after %s", revision, reused, err, time.Since(start), tc.want, tc.elapsed)
				}
				wantStored(t, table, 7, "v2", generation)
			})
		})
	}
}

// TestReplicasAgreeAfterALostReply has a's picker name another revision when
// it is asked again, which a must not serve once v1 may be public.
func TestReplicasAgreeAfterALostReply(t *testing.T) {
	c := newClock()
	store := newFakeSyncer()
	a, b := newTable(c.now, 1, 1024), newTable(c.now, 2, 1024)
	// The store keeps a's pick, but a does not learn that.
	store.during = func(ctx context.Context) error {
		_, _, _ = store.LocalSyncer.GetOrSet(ctx, a.coordKey, "7", madeAt(c.t, "v1", 0, 1))
		c.advance(time.Millisecond)
		return errDown
	}
	if revision, _, err := a.Assign(context.Background(), store, 7, always, pickEach("v1", "v2")); revision != "v1" || !errors.Is(err, errDown) {
		t.Fatalf("a got %q %v, want its own v1 and the failure", revision, err)
	}
	store.during = nil
	mustAssign(t, b, store, 7, always, "v2", "v1")
	// Both hold the same assignment, so they agree on what replaces it.
	mustAssign(t, a, store, 7, except("v1"), "v2", "v2")
	mustAssign(t, b, store, 7, except("v1"), "v3", "v2")
}

// TestCoverageIsRecheckedAfterGetOrSet has v1 lose coverage while the call
// that makes it public runs.
func TestCoverageIsRecheckedAfterGetOrSet(t *testing.T) {
	c := newClock()
	store := newFakeSyncer()
	a, b := newTable(c.now, 1, 1024), newTable(c.now, 2, 1024)
	lost := false
	store.during = func(context.Context) error {
		lost = true
		return nil
	}
	covered := func(revision string) bool { return revision != "v1" || !lost }
	if revision, _, err := a.Assign(context.Background(), store, 7, covered, pickEach("v1", "v2")); revision != "v2" || err != nil {
		t.Fatalf("got %q %v, want the covered v2", revision, err)
	}
	wantStored(t, a, 7, "v2", 1)
	// v2 is public too, so another replica gets it.
	mustAssign(t, b, store, 7, covered, "v3", "v2")
}

// TestAPublicRepickIsKeptWhenTheOldRevisionReturns has v1 covered again by
// the time v2 is public.
// A replica that asked before then serves v2, so going back would split the
// session.
func TestAPublicRepickIsKeptWhenTheOldRevisionReturns(t *testing.T) {
	table := newTable(newClock().now, 1, 1024)
	store := newFakeSyncer()
	mustAssign(t, table, store, 7, always, "v1", "v1")
	returned := false
	store.during = func(context.Context) error {
		returned = true
		return nil
	}
	mustAssign(t, table, store, 7, func(revision string) bool { return revision != "v1" || returned }, "v2", "v2")
}

// TestReplacementsShareOneTimeout has every call succeed after 400ms and
// every revision lose coverage while it is made public.
func TestReplacementsShareOneTimeout(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		table := newTable(time.Now, 1, 1024)
		store := newFakeSyncer()
		current := 0
		store.during = func(context.Context) error {
			time.Sleep(400 * time.Millisecond)
			current++
			return nil
		}
		revisions := []string{"v0", "v1", "v2", "v3", "v4", "v5"}
		revision, _, err := table.Assign(context.Background(), store, 7,
			func(revision string) bool { return revision == revisions[current] },
			func() string { return revisions[current] })
		if revision != "v3" || !errors.Is(err, context.DeadlineExceeded) || len(store.names) != 3 {
			t.Fatalf("got %q %v after %d calls, want the local pick v3 after 3 calls", revision, err, len(store.names))
		}
		wantStored(t, table, 7, "v3", 3)
	})
}

// TestAnEmptyPickAssignsNothing covers a caller with no revision to assign,
// which must not make other replicas see an assignment.
func TestAnEmptyPickAssignsNothing(t *testing.T) {
	table := newTable(newClock().now, 1, 1024)
	store := newFakeSyncer()
	mustAssign(t, table, store, 7, always, "", "")
	if table.Len() != 0 || len(store.names) != 0 {
		t.Fatalf("an empty pick stored %d entries and called GetOrSet for %q", table.Len(), store.names)
	}
	// The shard is free for the next decision.
	mustAssign(t, table, store, 7, always, "v1", "v1")
}

// uncoordinated is a fakeSyncer that does not support GetOrSet.
type uncoordinated struct{ *fakeSyncer }

func (uncoordinated) CheckCoordination() error { return errDown }

func TestGetOrSetIsSkippedWhenItCannotCoordinate(t *testing.T) {
	table := newTable(newClock().now, 1, 1024)
	store := newFakeSyncer()
	mustAssign(t, table, uncoordinated{store}, 7, always, "v1", "v1")
	if len(store.names) != 0 {
		t.Fatalf("GetOrSet was called for %q", store.names)
	}
	// The local syncer keeps every GetOrSet key for good, so it must get none.
	mustAssign(t, table, store.LocalSyncer, 8, always, "v1", "v1")
	if _, existed, _ := store.LocalSyncer.GetOrSet(context.Background(), table.coordKey, "8", Entry{}); existed {
		t.Fatal("the local syncer was asked to coordinate")
	}
}

// TestConcurrentDecisionsOnOneSessionAgree starts eight requests while the
// first one is still picking.
func TestConcurrentDecisionsOnOneSessionAgree(t *testing.T) {
	for name, covered := range map[string]func(string) bool{"first": always, "repick": except("v0")} {
		t.Run(name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				table := newTable(time.Now, 1, 1024)
				if name == "repick" {
					mustAssign(t, table, nil, 7, always, "v0", "v0")
				}
				revisions := []string{"v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8"}
				got := make([]string, len(revisions))
				var requests sync.WaitGroup
				for i, revision := range revisions {
					requests.Go(func() {
						got[i], _, _ = table.Assign(context.Background(), nil, 7, covered, func() string {
							time.Sleep(time.Second)
							return revision
						})
					})
				}
				requests.Wait()
				if slices.Sort(got); got[0] != got[len(got)-1] {
					t.Fatalf("concurrent requests for one session got %q", got)
				}
				if entry, _ := lookup(table, nil, 7); entry.Revision != got[0] {
					t.Fatalf("the requests got %s and the table stores %+v", got[0], entry)
				}
			})
		})
	}
}

func TestASlowGetOrSetDoesNotHoldUpAnotherSessionOfTheShard(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		table := newTable(time.Now, 1, 1024)
		store := newFakeSyncer()
		store.during = func(context.Context) error {
			time.Sleep(500 * time.Millisecond)
			return nil
		}
		start := time.Now()
		var requests sync.WaitGroup
		for _, key := range []uint64{7, Shards + 7} {
			requests.Go(func() { _, _, _ = table.Assign(context.Background(), store, key, always, pick("v1")) })
		}
		requests.Wait()
		wantStored(t, table, 7, "v1", 0)
		wantStored(t, table, Shards+7, "v1", 0)
		if elapsed := time.Since(start); elapsed != 500*time.Millisecond {
			t.Fatalf("two sessions of one shard took %s, want both calls at once in 500ms", elapsed)
		}
	})
}

// TestARequestThatEndsWhileItsShardIsHeldStoresNothing cancels a request
// that waits for another decision on its shard, before or after GetOrSet.
func TestARequestThatEndsWhileItsShardIsHeldStoresNothing(t *testing.T) {
	for _, tc := range []struct {
		name string
		// coordinated has the shard held from the GetOrSet call on, and
		// otherwise it is held from the start.
		coordinated bool
		// lost has the request's first pick lose coverage meanwhile.
		lost bool
		fail error
		want string
	}{
		{name: "before_get_or_set", want: "v1"},
		{name: "after_get_or_set", coordinated: true, want: "v1"},
		{name: "after_get_or_set_uncovered", coordinated: true, lost: true, want: "v2"},
		{name: "after_get_or_set_failed", coordinated: true, fail: errDown, want: "v1"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				table := newTable(time.Now, 1, 1024)
				held := table.decide[7]
				store := newFakeSyncer()
				lost := false
				store.during = func(context.Context) error {
					held <- struct{}{}
					lost = tc.lost
					return tc.fail
				}
				if !tc.coordinated {
					held <- struct{}{}
				}
				ctx, cancel := context.WithCancel(context.Background())
				time.AfterFunc(100*time.Millisecond, cancel)
				covered := func(revision string) bool { return revision != "v1" || !lost }
				revision, _, err := table.Assign(ctx, store, 7, covered, pickEach("v1", "v2"))
				if revision != tc.want || !errors.Is(err, context.Canceled) || (tc.fail != nil && !errors.Is(err, tc.fail)) {
					t.Fatalf("got %q %v, want %s with context.Canceled and %v", revision, err, tc.want, tc.fail)
				}
				wantNotStored(t, table, 7)
			})
		})
	}
}
