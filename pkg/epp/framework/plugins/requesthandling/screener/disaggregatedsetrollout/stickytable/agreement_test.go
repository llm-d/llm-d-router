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
	"math/rand/v2"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// agreementRevisions are the revisions of the agreement trials.
// The last one is always covered.
var agreementRevisions = []string{"r0", "r1", "r2", "r3"}

// coverageView is the coverage every replica of a trial sees.
type coverageView struct {
	mu      sync.Mutex
	lost    map[string]bool
	changes int
}

func (v *coverageView) set(revision string, lost bool) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.lost[revision] != lost {
		v.lost[revision] = lost
		v.changes++
	}
}

func (v *coverageView) covered(revision string) bool {
	v.mu.Lock()
	defer v.mu.Unlock()
	return !v.lost[revision]
}

func (v *coverageView) changeCount() int {
	v.mu.Lock()
	defer v.mu.Unlock()
	return v.changes
}

// trialReplica is one replica of a trial: its table, and its view of a store
// that every replica shares.
// It is the syncer of its table.
type trialReplica struct {
	*sharedStore
	table *Table
	// first is where this replica starts looking for a covered revision, so
	// replicas pick differently.
	first int
	view  *coverageView

	mu   sync.Mutex
	rng  *rand.Rand
	fail float64
	// loseReplies makes every failed call reach the store.
	loseReplies bool
	// landed is the last assignment of this replica that a failed call stored.
	landed Entry
	peers  []*Table
	// seen is the highest-ranked assignment a snapshot showed this replica.
	seen Entry
}

var errTrialStore = errors.New("store unavailable")

// GetOrSet takes up to 20ms on each side of the store, in steps of 2us, so it
// never coincides with a coverage change.
func (r *trialReplica) GetOrSet(ctx context.Context, key fwkdl.StateKey, id string, candidate any) (any, bool, error) {
	r.mu.Lock()
	before, after := evenDelay(r.rng, 20*time.Millisecond), evenDelay(r.rng, 20*time.Millisecond)
	failed, landed := r.rng.Float64() < r.fail, r.loseReplies || r.rng.IntN(2) == 0
	r.mu.Unlock()
	time.Sleep(before)
	if failed && !landed {
		return nil, false, errTrialStore
	}
	actual, existed, err := r.sharedStore.GetOrSet(ctx, key, id, candidate)
	time.Sleep(after)
	if failed {
		if !existed && err == nil {
			r.mu.Lock()
			r.landed = candidate.(Entry)
			r.mu.Unlock()
		}
		return nil, false, errTrialStore
	}
	return actual, existed, err
}

func (r *trialReplica) PeerSnapshot(spec fwkdl.CrossReplicaSpec, id string) (any, uint64, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	values := make([]any, 0, len(r.peers))
	for _, peer := range r.peers {
		values = append(values, peer.Spec().Read(id))
	}
	merged := spec.Aggregate(values)
	if entry, ok := merged.(Shard)[7]; ok && (r.seen == (Entry{}) || entry.precedes(r.seen)) {
		r.seen = entry
	}
	return merged, 1, true
}

// drop empties the snapshot, as when a peer's shards expire in the store.
func (r *trialReplica) drop() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.peers = nil
}

func (r *trialReplica) deliver(from *Table) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.peers = append(r.peers, from)
}

// assign decides the session, and checks that the stored assignment is not
// outranked by one the replica saw, whose delayed copy would undo it.
func (r *trialReplica) assign(t *testing.T) string {
	t.Helper()
	r.seen = Entry{}
	defer func() {
		if stored, ok := r.table.Lookup(nil, 7); !ok || (r.seen != (Entry{}) && r.seen.precedes(stored)) {
			t.Errorf("the replica stores %+v (%v) after it saw %+v", stored, ok, r.seen)
		}
	}()
	revision, _, err := r.table.Assign(context.Background(), r, 7, r.view.covered, func() string {
		for i := range agreementRevisions {
			if revision := agreementRevisions[(r.first+i)%len(agreementRevisions)]; r.view.covered(revision) {
				return revision
			}
		}
		return ""
	})
	if err != nil && !errors.Is(err, errTrialStore) {
		t.Errorf("Assign: %v", err)
	}
	return revision
}

func evenDelay(rng *rand.Rand, limit time.Duration) time.Duration {
	return 2 * time.Microsecond * time.Duration(rng.Int64N(int64(limit/(2*time.Microsecond))))
}

// agreementTrial has two replicas decide one session at about the same time,
// and returns what each served and whether coverage changed between their
// returns.
// The session starts new, held, idle past its expiry, or already re-picked,
// and its last holder's table reaches each replica before, during or after
// its decision.
// It can leave a replica's snapshot again.
// A session that is in use although its first assignment is old has reached
// both, since a use is published well within the replacement margin.
// With loseReplies, the store keeps what replica 0 sends but every reply to it
// is lost, and only trials where it serves its own stored pick are comparable.
func agreementTrial(t *testing.T, seed uint64, fail float64, loseReplies, regain bool) (served [2]string, comparable bool) {
	t.Helper()
	rng := rand.New(rand.NewPCG(seed, 1)) //nolint:gosec // reproducible trials
	store := newSharedStore()
	view := &coverageView{lost: map[string]bool{}}
	newReplica := func(id uint64) *trialReplica {
		return &trialReplica{
			sharedStore: store,
			table:       New(Config{StateKey: "test", Replica: id, IdleTTL: time.Minute, MaxSessions: 1024, Timeout: time.Second}),
			first:       rng.IntN(len(agreementRevisions) - 1),
			view:        view,
			rng:         rand.New(rand.NewPCG(seed, id)), //nolint:gosec // reproducible trials
		}
	}
	holder, replicas := newReplica(9), [2]*trialReplica{newReplica(2), newReplica(3)}

	inUse := false
	if history := rng.IntN(5); history > 0 {
		held := holder.assign(t)
		switch history {
		case 2: // Idle past the replacement margin.
			time.Sleep(2 * time.Minute)
		case 3: // Re-picked after its revision lost coverage for good.
			view.set(held, true)
			holder.first++
			holder.assign(t)
		case 4: // In use for longer than the replacement margin.
			for range 4 {
				time.Sleep(40 * time.Second)
				holder.assign(t)
			}
			inUse = true
		}
	}
	for i, r := range replicas {
		r.fail = fail
		if loseReplies {
			r.fail, r.loseReplies = float64(1-i), true
		}
		switch delivery := evenDelay(rng, 100*time.Millisecond); {
		case inUse || rng.IntN(3) == 0:
			r.deliver(holder.table)
		default:
			time.AfterFunc(delivery, func() { r.deliver(holder.table) })
		}
		if !inUse && rng.IntN(3) == 0 {
			time.AfterFunc(evenDelay(rng, 100*time.Millisecond), r.drop)
		}
	}
	// Coverage changes fall on odd microseconds, and everything else on even
	// ones, so no change ties with a decision.
	for _, revision := range agreementRevisions[:len(agreementRevisions)-1] {
		if rng.IntN(2) == 0 {
			continue
		}
		at := evenDelay(rng, 100*time.Millisecond) + time.Microsecond
		time.AfterFunc(at, func() { view.set(revision, true) })
		if regain {
			time.AfterFunc(at+2*time.Microsecond+evenDelay(rng, 40*time.Millisecond), func() { view.set(revision, false) })
		}
	}

	var changes [2]int
	var decided sync.WaitGroup
	for i, r := range replicas {
		start := evenDelay(rng, 60*time.Millisecond)
		decided.Go(func() {
			time.Sleep(start)
			served[i] = r.assign(t)
			changes[i] = view.changeCount()
			if !view.covered(served[i]) {
				t.Errorf("seed %d: replica %d served %s, which is not covered", seed, i, served[i])
			}
		})
	}
	decided.Wait()
	comparable = changes[0] == changes[1]
	if loseReplies {
		comparable = comparable && replicas[0].landed != (Entry{}) && served[0] == replicas[0].landed.Revision
	}

	time.Sleep(200 * time.Millisecond)
	for _, r := range replicas {
		r.fail = 0
	}
	if comparable && loseReplies && served[0] == served[1] {
		// The store is healthy again when the revision loses coverage, before
		// the replicas have each other's tables.
		last := agreementRevisions[len(agreementRevisions)-1]
		if served[0] == last {
			view.set(agreementRevisions[0], false)
		}
		view.set(served[0], true)
		if a, b := replicas[0].assign(t), replicas[1].assign(t); a != b {
			t.Errorf("seed %d: after %s lost coverage the replicas serve %s and %s", seed, served[0], a, b)
		}
	}

	// Once each has the other's table and coverage rests, they agree in every
	// case.
	for i, r := range replicas {
		r.deliver(replicas[1-i].table)
	}
	for _, r := range replicas {
		if err := r.table.Publish(context.Background(), r); err != nil {
			t.Error(err)
		}
	}
	if a, b := replicas[0].assign(t), replicas[1].assign(t); a != b {
		t.Errorf("seed %d: after exchanging tables the replicas serve %s and %s", seed, a, b)
	}
	return served, comparable
}

// TestReplicasThatDecideTogetherServeOneRevision checks the promise of
// coordinated decisions on random schedules.
// Two replicas whose decisions ended under the same coverage serve the same
// revision when every GetOrSet succeeds and a lost revision stays lost.
// So do replicas of which one stored its pick but lost the reply, and they
// also agree on the replacement of that revision.
// With other failed calls, or a revision covered again within the exchange,
// one replica can hold an assignment the other cannot know yet, so those
// trials check only that the replicas agree once they have each other's
// tables.
func TestReplicasThatDecideTogetherServeOneRevision(t *testing.T) {
	for _, tc := range []struct {
		name        string
		fail        float64
		loseReplies bool
		regain      bool
		trials      int
		// comparable is how many trials must be comparable at least.
		comparable int
	}{
		{name: "coordinated", trials: 300, comparable: 150},
		{name: "lost_replies", loseReplies: true, trials: 600, comparable: 30},
		{name: "failing_store", fail: 0.3, trials: 300, comparable: 150},
		{name: "coverage_returns", regain: true, trials: 300, comparable: 100},
	} {
		t.Run(tc.name, func(t *testing.T) {
			compared, differed := 0, 0
			for seed := range uint64(tc.trials) {
				synctest.Test(t, func(t *testing.T) {
					served, comparable := agreementTrial(t, seed, tc.fail, tc.loseReplies, tc.regain)
					if !comparable {
						return
					}
					compared++
					if served[0] != served[1] {
						differed++
						if tc.fail == 0 && !tc.regain {
							t.Errorf("seed %d: the replicas served %s and %s", seed, served[0], served[1])
						}
					}
				})
			}
			t.Logf("%d of %d trials ended under one coverage view, and the replicas differed in %d", compared, tc.trials, differed)
			if compared < tc.comparable {
				t.Fatalf("only %d of %d trials were comparable, want at least %d", compared, tc.trials, tc.comparable)
			}
		})
	}
}
