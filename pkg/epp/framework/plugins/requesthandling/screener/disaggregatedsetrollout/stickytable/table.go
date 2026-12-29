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

// Package stickytable keeps a session-to-revision table that EPP replicas
// share through a CrossReplicaSyncer.
// It merges the replicas' copies of each assignment the same way on every
// replica, bounds the sessions it holds, and arbitrates first assignments
// through GetOrSet.
//
// Assignments carry the wall-clock time of the replica that wrote them, so the
// table assumes that the replicas' clocks are synchronized.
// A decision waits a margin beyond IdleTTL for a peer's use to arrive.
// A clock that runs ahead uses up that margin, and then the replica can replace
// an assignment that a peer still used within IdleTTL.
// A full shard frees the slots of entries idle past IdleTTL without the margin,
// so there any lead can drop one early.
// A use stamped ahead of a peer's clock keeps the assignment on that peer for
// that much longer than IdleTTL.
package stickytable

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// Shards is how many IDs the table is published under.
// Every replica publishes all of them, so a replica accepts a peer's shard
// for every ID it publishes itself.
const Shards = 64

// DefaultRefreshInterval is how often every shard is sent, changed or not.
// It is half the syncers' default state TTL of 2s, so a peer keeps an
// unchanged shard through one missed or late refresh.
const DefaultRefreshInterval = time.Second

// Entry is the assignment of one session key.
type Entry struct {
	Revision string
	// Generation counts the forced re-picks of the key.
	// A re-pick after coverage loss is one generation above the entry it
	// replaces, so an older assignment cannot win again.
	Generation uint64
	// AssignedAt is when this generation was assigned, in Unix nanoseconds.
	AssignedAt int64
	// Replica is a random ID of the replica that assigned this generation.
	// It breaks ties of AssignedAt and is a number to keep entries small.
	Replica uint64
	// UsedAt is the latest request of the key on any replica, in Unix
	// nanoseconds.
	UsedAt int64
}

// precedes reports whether e wins over other as the assignment of one key.
// A higher generation wins, then the earlier assignment, then the smaller
// replica and revision, so every replica picks the same entry.
func (e Entry) precedes(other Entry) bool {
	if e.Generation != other.Generation {
		return e.Generation > other.Generation
	}
	if e.AssignedAt != other.AssignedAt {
		return e.AssignedAt < other.AssignedAt
	}
	if e.Replica != other.Replica {
		return e.Replica < other.Replica
	}
	return e.Revision < other.Revision
}

// Merge returns the winning assignment of a and b with the latest use of
// either.
// It is commutative, associative and idempotent, so replicas that receive the
// same entries in any order and any number of times agree.
func Merge(a, b Entry) Entry {
	winner := a
	if b.precedes(a) {
		winner = b
	}
	winner.UsedAt = max(a.UsedAt, b.UsedAt)
	return winner
}

// Shard is the part of a replica's table published under one shard ID.
type Shard map[uint64]Entry

// Clone implements fwkdl.Cloneable.
func (s Shard) Clone() fwkdl.Cloneable {
	clone := make(Shard, len(s))
	for key, entry := range s {
		clone[key] = entry
	}
	return clone
}

// ShardID returns the ID the shard holding key is published under.
func ShardID(key uint64) string {
	return shardID(int(key % Shards))
}

func shardID(index int) string {
	return fmt.Sprintf("%02x", index)
}

// Config configures a Table.
type Config struct {
	// StateKey namespaces the table in the syncer.
	// Deployments that share a store must use different keys.
	StateKey fwkdl.StateKey
	// Replica identifies this replica in assignments.
	Replica uint64
	// IdleTTL is how long an assignment stays after its last use.
	// A decision replaces it only 2*(RefreshInterval+Timeout) later, so a use
	// on another replica can reach this one first.
	IdleTTL time.Duration
	// MaxSessions bounds the entries this replica holds.
	// Zero or less holds none.
	MaxSessions int
	// Timeout bounds the GetOrSet calls of one assignment together, and each
	// unit of a publish.
	Timeout time.Duration
	// RefreshInterval is how often Publish sends every shard.
	// Between refreshes it sends only the shards whose assignments changed.
	// Zero means DefaultRefreshInterval.
	RefreshInterval time.Duration
	// Now returns the current time; nil means time.Now.
	Now func() time.Time
}

// Table is one replica's copy of the shared session table.
type Table struct {
	cfg Config
	// capacity is how many entries each shard holds.
	// The shards' capacities sum to MaxSessions.
	capacity [Shards]int
	shardIDs []string
	spec     fwkdl.CrossReplicaSpec
	coordKey fwkdl.StateKey
	now      func() time.Time

	// decide serializes the decisions on the keys of one shard, so concurrent
	// requests for a key all get the revision the table stores.
	decide [Shards]shardLock
	// publishing serializes Publish calls, so a send that read a shard earlier
	// cannot overwrite a later send of it.
	publishing shardLock

	mu     sync.Mutex
	shards [Shards]Shard
	// dirty marks the shards with an assignment not yet sent.
	dirty [Shards]bool
	// refreshedAt is when Publish last sent every shard.
	refreshedAt time.Time
	// refreshes counts the refreshes that sent every shard without an error.
	refreshes int
	// loaded is set once a publish after two refreshes found a peer behind
	// every shard.
	loaded bool
}

// progressAfter is how long a GetOrSet or a publish runs before it is logged.
const progressAfter = time.Second

// logIfSlow logs the message msg returns once at default verbosity if the
// operation it starts timing is still running after progressAfter.
// It logs at most once per request or publish, which is the verbosity the
// repository uses for once-per-request signals.
// msg is called then, so it can name the step the operation is in.
// The returned function ends the timing and is called when the operation
// ends.
func logIfSlow(ctx context.Context, msg func() string, keysAndValues ...any) func() bool {
	return time.AfterFunc(progressAfter, func() {
		log.FromContext(ctx).V(logutil.DEFAULT).Info(msg(), keysAndValues...)
	}).Stop
}

// shardLock is a mutex whose waiters can give up when their context ends.
type shardLock chan struct{}

// lock takes l, or returns ctx's error if ctx ends first.
// A free lock is taken even when ctx has ended.
func (l shardLock) lock(ctx context.Context) error {
	select {
	case l <- struct{}{}:
		return nil
	default:
	}
	select {
	case l <- struct{}{}:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (l shardLock) unlock() { <-l }

// ErrFull reports a key that was not stored because its shard is full.
// A new key is not stored in a full shard.
// A key with a peer's assignment is not stored when every entry of the shard
// was used no earlier than it.
var ErrFull = errors.New("sticky table shard is full")

// New returns an empty table.
func New(cfg Config) *Table {
	t := &Table{
		cfg:      cfg,
		coordKey: cfg.StateKey + ":first",
		now:      cfg.Now,
	}
	if t.now == nil {
		t.now = time.Now
	}
	// The remainder of MaxSessions goes to the first shards, so the table
	// never holds more than MaxSessions.
	// Below 64 sessions some shards hold none, and their keys are not stored.
	// A negative MaxSessions counts as zero, so no capacity is negative.
	maxSessions := max(cfg.MaxSessions, 0)
	for i := range t.capacity {
		t.capacity[i] = maxSessions / Shards
		if i < maxSessions%Shards {
			t.capacity[i]++
		}
	}
	if t.cfg.RefreshInterval <= 0 {
		t.cfg.RefreshInterval = DefaultRefreshInterval
	}
	t.publishing = make(shardLock, 1)
	for i := range Shards {
		t.decide[i] = make(shardLock, 1)
		t.shards[i] = Shard{}
		t.shardIDs = append(t.shardIDs, shardID(i))
	}
	t.spec = fwkdl.CrossReplicaSpec{
		StateKey:  t.cfg.StateKey,
		Read:      t.read,
		Aggregate: t.aggregate,
		StateTTL:  3 * t.cfg.RefreshInterval,
	}
	return t
}

// Spec returns what the table publishes.
// Read returns an empty shard for an unknown ID, never nil, so a syncer can
// take the value type from any ID.
// StateTTL asks the syncer to keep a shard through two missed refreshes.
func (t *Table) Spec() fwkdl.CrossReplicaSpec {
	return t.spec
}

func (t *Table) read(id string) fwkdl.Cloneable {
	index, err := strconv.ParseUint(id, 16, 8)
	if err != nil || index >= Shards {
		return Shard{}
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.shards[index].Clone()
}

// within reports whether at is no more than ttl before now.
func within(at int64, now time.Time, ttl time.Duration) bool {
	return now.UnixNano()-at <= ttl.Nanoseconds()
}

// replaceableAfter is how long after its last use an assignment may be
// replaced.
// A use reaches peers with this replica's next refresh, and a peer reads it
// with its own next refresh, each sent within Timeout.
// Until then a peer may not have seen a use within IdleTTL, so an assignment
// is kept that much longer before a decision replaces it.
func (t *Table) replaceableAfter() time.Duration {
	return t.cfg.IdleTTL + 2*(t.cfg.RefreshInterval+t.cfg.Timeout)
}

// mergeLive merges two copies of one key's entry, ignoring a copy that is
// idle past ttl.
// An expired assignment is gone, so it must not win over a newer one and take
// that one's last use.
func (t *Table) mergeLive(a Entry, aok bool, b Entry, bok bool, now time.Time, ttl time.Duration) (Entry, bool) {
	aok = aok && within(a.UsedAt, now, ttl)
	bok = bok && within(b.UsedAt, now, ttl)
	switch {
	case aok && bok:
		return Merge(a, b), true
	case aok:
		return a, true
	case bok:
		return b, true
	}
	return Entry{}, false
}

// aggregate merges peer shards key by key, dropping copies idle past the
// replacement margin first.
// A copy past IdleTTL but within the margin is kept, so a replica that
// publishes before a peer's last use reaches it does not lose the assignment
// its next decision must keep.
// With no values it returns a nil Shard, and with values a non-nil one, so a
// nil peer snapshot tells that no peer published the shard.
func (t *Table) aggregate(values []any) any {
	if len(values) == 0 {
		return Shard(nil)
	}
	now := t.now()
	merged := Shard{}
	for _, value := range values {
		shard, _ := value.(Shard)
		for key, entry := range shard {
			current, ok := merged[key]
			if winner, live := t.mergeLive(current, ok, entry, true, now, t.replaceableAfter()); live {
				merged[key] = winner
			}
		}
	}
	return merged
}

// peerEntry returns the peers' entry of key from the shard the syncer last
// received.
// It is read before any table lock is taken, since a syncer can read the
// table while it holds its own locks.
func (t *Table) peerEntry(syncer fwkdl.CrossReplicaSyncer, key uint64) (Entry, bool) {
	reader, ok := syncer.(fwkdl.CrossReplicaPeerReader)
	if !ok {
		return Entry{}, false
	}
	value, _, ok := reader.PeerSnapshot(t.Spec(), t.shardIDs[key%Shards])
	if !ok {
		return Entry{}, false
	}
	shard, _ := value.(Shard)
	entry, ok := shard[key]
	return entry, ok
}

// current returns the assignment of key from this replica's entry and peer,
// the peers' entry, ignoring a copy idle past ttl.
func (t *Table) current(key uint64, peer Entry, hasPeer bool, now time.Time, ttl time.Duration) (Entry, bool) {
	t.mu.Lock()
	local, ok := t.shards[key%Shards][key]
	t.mu.Unlock()
	return t.mergeLive(local, ok, peer, hasPeer, now, ttl)
}

// Assign returns the revision of key.
// A live entry whose revision covered accepts is reused and touched.
// An entry is live here until its last use is past IdleTTL plus a margin for
// a use on another replica to reach this one.
// Otherwise pick chooses the revision: a key seen before gets the next
// generation, and a new key gets its first assignment.
//
// Both go through the syncer's GetOrSet when the syncer shares state with
// peers and supports it, so concurrent requests on different replicas agree.
// An assignment is public once GetOrSet has returned it, whichever replica
// made it, since any replica can read it from then on.
// Assign therefore repeats two steps until it can serve:
//
//  1. Rank the assignment GetOrSet returned with the table's and the peers'.
//     When the highest-ranked live one is covered, serve and store it.
//  2. Otherwise commit a replacement through GetOrSet, one generation above
//     the highest-ranked assignment and under a name that one determines, so
//     replicas that replace the same assignment agree on one replacement.
//
// The ranking precedes every commit, so a replacement is not made public for
// a session this replica already knows a usable assignment of.
// A replacement that lost coverage by the time it returns is replaced the
// same way.
// The calls share one Timeout.
// When a call fails or the Timeout is spent, step 1 is repeated once and then
// the request's own pick is stored.
// Whether the store kept it is unknown then, so it keeps the identity it was
// sent with, and it still outranks every assignment the request rejected.
//
// Decisions on one key are serialized, and every caller gets the revision the
// table stores.
// reused reports that an existing assignment was returned.
// When ctx ends while the request waits for another decision on the shard, a
// revision is returned with ctx's error and nothing is stored.
// The returned error is ErrFull, a GetOrSet failure after which the local
// pick is used, ctx's error, or a join of them; the revision is valid in
// every case, and empty only when pick returns none.
func (t *Table) Assign(
	ctx context.Context,
	syncer fwkdl.CrossReplicaSyncer,
	key uint64,
	covered func(revision string) bool,
	pick func() string,
) (revision string, reused bool, err error) {
	// The progress line names the step the assignment is in when it is
	// written.
	var phase atomic.Pointer[string]
	setPhase := func(p string) { phase.Store(&p) }
	setPhase("waiting for the shard's decision lock")
	stop := logIfSlow(ctx, func() string { return "sticky assignment is still " + *phase.Load() }, "key", key, "timeout", t.cfg.Timeout)
	defer stop()
	coordinated := coordinates(syncer)
	decide := t.decide[key%Shards]

	var (
		// top is the highest-ranked assignment GetOrSet returned or this
		// request rejected.
		// It is kept across a call, since a peer's copy can leave the snapshot
		// meanwhile and come back after the decision.
		top Entry
		// candidate is the assignment this request built last.
		candidate Entry
		// held is set once this replica or a peer held a live assignment.
		// Storing one for such a key may evict another entry.
		held bool
		// coordErr is the GetOrSet failure that ended coordination.
		coordErr error
	)
	// deadline ends the GetOrSet calls, counted from the first one.
	var deadline time.Time
	step := "deciding"
	for {
		// The peers' entry is read before the locks, since a syncer can read
		// the table while it holds its own.
		peer, hasPeer := t.peerEntry(syncer, key)
		if err := decide.lock(ctx); err != nil {
			// Another decision holds the shard past this request's deadline,
			// so nothing is stored.
			// Coverage may have changed during GetOrSet, and an uncovered or
			// expired assignment is not served.
			err = errors.Join(err, coordErr)
			for _, decided := range []Entry{top, candidate} {
				if decided != (Entry{}) && within(decided.UsedAt, t.now(), t.replaceableAfter()) && covered(decided.Revision) {
					return decided.Revision, !sameAssignment(decided, candidate), err
				}
			}
			return pick(), false, err
		}
		setPhase(step)
		now := t.now()
		known, live := t.current(key, peer, hasPeer, now, t.replaceableAfter())
		held = held || live
		known, live = t.mergeLive(known, live, top, top != (Entry{}), now, t.replaceableAfter())
		if live && covered(known.Revision) {
			defer decide.unlock()
			// The use is taken after the callback, which may have been slow.
			now := t.now()
			// A peer's later use is kept, as a merge would keep it.
			known.UsedAt = max(known.UsedAt, now.UnixNano())
			// known outranks the table's entry, so the store keeps it.
			stored, err := t.store(key, known, now, held)
			return stored.Revision, !sameAssignment(known, candidate), joinErr(err, coordErr)
		}

		// The next assignment is one generation above top and named by it.
		// An expired one counts, because its replacement may be public already
		// under the name it determines.
		if live && (top == (Entry{}) || known.precedes(top)) {
			top = known
		}
		var generation uint64
		if top != (Entry{}) {
			generation = top.Generation + 1
		}
		if coordErr != nil && candidate.Generation == generation && covered(candidate.Revision) {
			// The failed call may have stored candidate, and another replica
			// may use it, so it is kept as it was sent.
			candidate.UsedAt = t.now().UnixNano()
		} else {
			revision := pick()
			if revision == "" {
				decide.unlock()
				return "", false, coordErr
			}
			at := t.now().UnixNano()
			candidate = Entry{Revision: revision, Generation: generation, AssignedAt: at, Replica: t.cfg.Replica, UsedAt: at}
		}
		if !coordinated || coordErr != nil {
			defer decide.unlock()
			// The candidate outranks the live entry it replaces, if any, so
			// the table stores it as built.
			stored, err := t.store(key, candidate, t.now(), held)
			return stored.Revision, false, joinErr(err, coordErr)
		}
		name := strconv.FormatUint(key, 16)
		if top != (Entry{}) {
			name = replacementName(key, top)
		} else if !t.hasRoom(key, now) {
			// A new key the table cannot hold is rejected before it reaches
			// the syncer, so it leaves no coordination entry behind.
			// First requests that pass this check together can still find the
			// shard full after GetOrSet, and the store then returns ErrFull.
			decide.unlock()
			return candidate.Revision, false, ErrFull
		}

		// The syncer call runs unlocked, so a slow store does not hold up
		// other keys of the shard.
		decide.unlock()
		if deadline.IsZero() {
			deadline = time.Now().Add(t.cfg.Timeout)
		}
		setPhase("waiting for GetOrSet")
		var public Entry
		if public, coordErr = t.commit(ctx, deadline, syncer, name, candidate); coordErr == nil {
			top = public
		}
		step = "settling"
		setPhase("waiting for the shard's decision lock to settle")
	}
}

// commit stores candidate in the syncer under name and returns the assignment
// that name has.
// It makes no call past deadline, so the replacements of one request end
// with its Timeout even when each call succeeds.
func (t *Table) commit(ctx context.Context, deadline time.Time, syncer fwkdl.CrossReplicaSyncer, name string, candidate Entry) (Entry, error) {
	ctx, cancel := context.WithDeadline(ctx, deadline)
	defer cancel()
	if err := ctx.Err(); err != nil {
		return Entry{}, fmt.Errorf("sticky assignment: %w", err)
	}
	actual, existed, err := syncer.GetOrSet(ctx, t.coordKey, name, candidate)
	if err != nil {
		return Entry{}, fmt.Errorf("sticky assignment: %w", err)
	}
	if !existed {
		// The request uses it now, however long the call took.
		candidate.UsedAt = t.now().UnixNano()
		return candidate, nil
	}
	entry, ok := actual.(Entry)
	if !ok {
		return Entry{}, fmt.Errorf("sticky assignment: unexpected value %T", actual)
	}
	// The coordination entry is written once, so it tells no later use.
	entry.UsedAt = entry.AssignedAt
	return entry, nil
}

// sameAssignment reports whether a and b differ at most in their last use.
func sameAssignment(a, b Entry) bool {
	a.UsedAt = b.UsedAt
	return a == b
}

// joinErr joins the errors, and returns the only one unwrapped.
func joinErr(a, b error) error {
	if a == nil {
		return b
	}
	if b == nil {
		return a
	}
	return errors.Join(a, b)
}

// replacementName is the coordination name of the assignment that replaces
// rejected, an assignment of key that GetOrSet returned.
// It names every field of rejected but its last use, so it differs from the
// name of any other assignment's replacement.
// It contains a slash, so it is never a first assignment's name.
func replacementName(key uint64, rejected Entry) string {
	return fmt.Sprintf("%x/%d/%d/%d/%s", key, rejected.Generation, rejected.AssignedAt, rejected.Replica, rejected.Revision)
}

// coordinates reports whether first assignments go through the syncer's
// GetOrSet.
// Only a syncer that shares state with peers is used.
// The local syncer shares nothing and never expires a GetOrSet key, so using
// it would keep every key ever assigned.
// A nil syncer is not a peer reader.
func coordinates(syncer fwkdl.CrossReplicaSyncer) bool {
	if _, ok := syncer.(fwkdl.CrossReplicaPeerReader); !ok {
		return false
	}
	checker, ok := syncer.(fwkdl.CoordinationChecker)
	return !ok || checker.CheckCoordination() == nil
}

// hasRoom reports whether the shard of key has a free slot.
func (t *Table) hasRoom(key uint64, now time.Time) bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.roomLocked(key%Shards, now)
}

// roomLocked reports whether shard index has a free slot, and drops its idle
// entries when it has none.
func (t *Table) roomLocked(index uint64, now time.Time) bool {
	if len(t.shards[index]) < t.capacity[index] {
		return true
	}
	// A full shard frees the slots of entries idle past IdleTTL.
	// It does not wait for the replacement margin on purpose: a use on another
	// replica that has not arrived yet can be lost here, but waiting would turn
	// new sessions away for entries that are most likely over.
	t.sweepLocked(index, now, t.cfg.IdleTTL)
	return len(t.shards[index]) < t.capacity[index]
}

// store merges entry into this replica's table and returns the stored
// winner.
// An entry of the key idle past the replacement margin is replaced, not
// merged.
// A new key or a changed assignment marks the shard for the next Publish.
// A use alone does not, and the next refresh carries it, so request traffic
// does not resend shards.
// When the shard has no free slot, entry is returned with ErrFull and not
// stored, unless evict is set and the shard's least recently used entry was
// used before entry.
// That entry is then dropped to make room, so the shard never holds more
// than its capacity.
// Callers set evict for a key that already has an assignment: a use or a
// re-pick of a peer's entry, which this replica could not record otherwise.
// A new key never evicts, so a full shard keeps the sessions it holds.
// An evicted entry lives on at peers that adopted it, and a request for it
// here reuses their copy; with no copy left, its next request is a new key.
func (t *Table) store(key uint64, entry Entry, now time.Time, evict bool) (Entry, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	index := key % Shards
	shard := t.shards[index]
	// An entry within the replacement margin is merged, as decisions treat
	// it as live.
	if current, ok := shard[key]; ok && within(current.UsedAt, now, t.replaceableAfter()) {
		merged := Merge(current, entry)
		shard[key] = merged
		// A use alone does not mark the shard.
		assignment := merged
		assignment.UsedAt = current.UsedAt
		if assignment != current {
			t.dirty[index] = true
		}
		return merged, nil
	}
	if !t.roomLocked(index, now) && (!evict || !t.evictLocked(index, entry.UsedAt)) {
		return entry, ErrFull
	}
	shard[key] = entry
	t.dirty[index] = true
	return entry, nil
}

// evictLocked drops the least recently used entry of shard index, the
// smallest key among entries used together, when it was used before usedAt.
// It reports whether it dropped one.
func (t *Table) evictLocked(index uint64, usedAt int64) bool {
	var victim uint64
	var oldest int64
	found := false
	for key, entry := range t.shards[index] {
		if !found || entry.UsedAt < oldest || (entry.UsedAt == oldest && key < victim) {
			victim, oldest, found = key, entry.UsedAt, true
		}
	}
	if !found || oldest >= usedAt {
		return false
	}
	delete(t.shards[index], victim)
	return true
}

// sweepLocked drops the entries of one shard idle past ttl.
// Requests sweep only a full shard, so a rejected key costs at most one
// shard scan.
func (t *Table) sweepLocked(index uint64, now time.Time, ttl time.Duration) {
	shard := t.shards[index]
	for key, entry := range shard {
		if !within(entry.UsedAt, now, ttl) {
			delete(shard, key)
		}
	}
}

// Sessions returns how many sessions used within IdleTTL this replica holds.
// It counts the sessions assigned here and those adopted from peers, since
// both take slots.
// Replicas that share the table count about the same sessions, and differ by
// what has not reached a peer yet or was evicted from a full shard.
// An entry idle past IdleTTL is not counted although it stays in the table
// until a publish or a full shard drops it, since a new session takes its
// slot.
// It holds the lock for one shard at a time, so a request waits for at most
// one shard's scan.
// It is meant for a periodic caller, not for every request.
func (t *Table) Sessions() int {
	now := t.now()
	total := 0
	for i := range t.shards {
		t.mu.Lock()
		for _, entry := range t.shards[i] {
			if within(entry.UsedAt, now, t.cfg.IdleTTL) {
				total++
			}
		}
		t.mu.Unlock()
	}
	return total
}

// Len returns how many entries this replica holds, idle ones included.
func (t *Table) Len() int {
	t.mu.Lock()
	defer t.mu.Unlock()
	total := 0
	for _, shard := range t.shards {
		total += len(shard)
	}
	return total
}

// dueShards returns the IDs Publish sends now: every shard once per
// RefreshInterval, and otherwise the shards with an unsent change.
// It clears their marks, so a change made during the send is sent next time.
// refresh reports whether the IDs are a refresh of every shard.
func (t *Table) dueShards(now time.Time) (ids []string, refresh bool) {
	t.mu.Lock()
	defer t.mu.Unlock()
	refresh = now.Sub(t.refreshedAt) >= t.cfg.RefreshInterval
	if refresh {
		t.refreshedAt = now
	}
	for i, id := range t.shardIDs {
		if refresh || t.dirty[i] {
			ids = append(ids, id)
			t.dirty[i] = false
		}
	}
	return ids, refresh
}

// Loaded reports whether the table holds the peers' assignments.
// It becomes true once two refreshes of every shard have succeeded, one
// RefreshInterval apart, and a publish after them read a snapshot from at
// least one peer for every shard.
// Redis returns the peers' shards with the first refresh.
// A p2p replica accepts shards only under IDs it sent itself, so the peers'
// shards arrive with their refreshes after this replica's first one, or when
// a peer connects after it.
// A send that reaches no peer succeeds too, which is why a refresh alone
// does not load the table.
// With no peer at all the table never loads, and the caller decides how long
// to wait.
func (t *Table) Loaded() bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.loaded
}

// markDirty marks the shard published under id for the next Publish.
func (t *Table) markDirty(id string) {
	if index, err := strconv.ParseUint(id, 16, 8); err == nil && index < Shards {
		t.mu.Lock()
		t.dirty[index] = true
		t.mu.Unlock()
	}
}

// Publish sends the due shards through syncer, then adopts the live peer
// entries the syncer holds and drops idle ones.
// A shard whose send fails is sent again on the next Publish.
// Adopting keeps a session's assignment after the replica that made it
// exits, and it does not count as a use, so background publishing never
// keeps an idle session alive.
// Adopted entries are not marked, since their replica already sent them,
// and the next refresh sends them on.
// Adoption waits for shards that decisions hold for at most Timeout in all,
// and a shard it gives up on is adopted by a later Publish.
// An ended ctx stops adoption before the next shard, and Publish then returns
// the ctx error even when it had nothing to send.
func (t *Table) Publish(ctx context.Context, syncer fwkdl.CrossReplicaSyncer) error {
	// The progress line names the phase the publish is in when it is written.
	// It is timed from the start, so a publish held up by another one is
	// logged too.
	// Adoption waits for each shard's decisions, so it can stall as well.
	var phase atomic.Pointer[string]
	setPhase := func(p string) { phase.Store(&p) }
	setPhase("waiting for another publish")
	stop := logIfSlow(ctx, func() string { return "sticky table publish is still " + *phase.Load() }, "timeout", t.cfg.Timeout)
	defer stop()
	// Publishes run one at a time, so a send that read a shard earlier never
	// overwrites a later send of it.
	if err := t.publishing.lock(ctx); err != nil {
		return err
	}
	defer t.publishing.unlock()
	setPhase("sending shards")
	spec := t.Spec()
	var errs []error
	ids, refresh := t.dueShards(t.now())
	if batch, ok := syncer.(fwkdl.CrossReplicaBatchSyncer); ok {
		// A batch syncer is not called when no shard is due.
		if len(ids) > 0 {
			for id, err := range batch.SetBatch(ctx, spec, ids, t.cfg.Timeout) {
				t.markDirty(id)
				errs = append(errs, fmt.Errorf("shard %s: %w", id, err))
			}
		}
	} else {
		// Each send gets its own Timeout, as a batch send does.
		// The sends run concurrently, at most Shards of them, so a stuck store
		// holds up publishing and adoption for about one Timeout, not one per
		// shard.
		failed := make([]error, len(ids))
		var sends sync.WaitGroup
		for i, id := range ids {
			sends.Go(func() {
				setCtx, cancel := context.WithTimeout(ctx, t.cfg.Timeout)
				defer cancel()
				failed[i] = syncer.Set(setCtx, spec, id)
			})
		}
		sends.Wait()
		for i, err := range failed {
			if err != nil {
				t.markDirty(ids[i])
				errs = append(errs, fmt.Errorf("shard %s: %w", ids[i], err))
			}
		}
	}
	setPhase("adopting peer entries")
	if refresh && len(errs) == 0 {
		t.mu.Lock()
		t.refreshes++
		t.mu.Unlock()
	}
	reader, _ := syncer.(fwkdl.CrossReplicaPeerReader)
	// Adoption waits for held shards for one Timeout in all, not one per
	// shard, so a publish ends within about two Timeouts and the next
	// refresh is not held up.
	// A free shard's lock is taken even after the budget has run out.
	budget, endBudget := context.WithTimeout(ctx, t.cfg.Timeout)
	defer endBudget()
	fromPeers := 0
	for i, id := range t.shardIDs {
		var peer Shard
		if reader != nil {
			if value, _, ok := reader.PeerSnapshot(spec, id); ok {
				peer, _ = value.(Shard)
			}
		}
		// An ended ctx stops adoption before the next shard.
		// The check is needed because a free shard's lock is taken even when
		// ctx has ended, as Assign requires.
		if err := ctx.Err(); err != nil {
			errs = append(errs, fmt.Errorf("adopting shard %s: %w", id, err))
			break
		}
		// Adoption waits for the shard's decisions, so a decision never
		// returns a revision that a peer entry replaced while it ran.
		// The wait is bounded by the adoption budget and ctx.
		// A shard it gives up on is not adopted this time.
		// When ctx has ended, the check above stops the publish at the next
		// shard.
		if err := t.decide[i].lock(budget); err != nil {
			errs = append(errs, fmt.Errorf("adopting shard %s: %w", id, err))
			continue
		}
		if peer != nil {
			fromPeers++
		}
		t.mu.Lock()
		// The time is read with the locks held, since a decision can hold the
		// shard for a while.
		now := t.now()
		// Local entries idle past the replacement margin go first, so their
		// slots take live peer entries.
		// One within the margin stays, since a decision would still keep it.
		t.sweepLocked(uint64(i), now, t.replaceableAfter())
		shard := t.shards[i]
		var added []uint64
		for key, entry := range peer {
			// A key published under another shard's ID is not adopted, so
			// one peer cannot fill every shard with the same keys.
			if key%Shards != uint64(i) || !within(entry.UsedAt, now, t.replaceableAfter()) {
				continue
			}
			// The local entry survived the sweep above, so both copies are
			// live.
			if current, ok := shard[key]; ok {
				shard[key] = Merge(current, entry)
			} else {
				added = append(added, key)
			}
		}
		// When the new keys do not all fit, the most recently used are
		// kept, so the choice does not depend on map order.
		if free := t.capacity[i] - len(shard); len(added) > free {
			slices.SortFunc(added, func(x, y uint64) int {
				if c := cmp.Compare(peer[y].UsedAt, peer[x].UsedAt); c != 0 {
					return c
				}
				return cmp.Compare(x, y)
			})
			// The shard never holds more than its capacity, so free is not
			// negative.
			added = added[:free]
		}
		for _, key := range added {
			shard[key] = peer[key]
		}
		t.mu.Unlock()
		t.decide[i].unlock()
	}
	// The refresh count never decreases, so a loaded table stays loaded.
	t.mu.Lock()
	if fromPeers == Shards && t.refreshes >= 2 {
		t.loaded = true
	}
	t.mu.Unlock()
	return errors.Join(errs...)
}
