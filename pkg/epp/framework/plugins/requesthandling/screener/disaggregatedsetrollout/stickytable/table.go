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
	return t
}

// Spec returns what the table publishes.
// Read returns an empty shard for an unknown ID, never nil, so a syncer can
// take the value type from any ID.
// StateTTL asks the syncer to keep a shard through two missed refreshes.
func (t *Table) Spec() fwkdl.CrossReplicaSpec {
	return fwkdl.CrossReplicaSpec{
		StateKey:  t.cfg.StateKey,
		Read:      t.read,
		Aggregate: t.aggregate,
		StateTTL:  3 * t.cfg.RefreshInterval,
	}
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
	value, _, ok := reader.PeerSnapshot(t.Spec(), ShardID(key))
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

// Lookup returns the live assignment of key, merging this replica's entry
// with the peers' shard the syncer last received.
func (t *Table) Lookup(syncer fwkdl.CrossReplicaSyncer, key uint64) (Entry, bool) {
	peer, hasPeer := t.peerEntry(syncer, key)
	return t.current(key, peer, hasPeer, t.now(), t.cfg.IdleTTL)
}

// Assign returns the revision of key.
// A live entry whose revision covered accepts is reused and touched.
// An entry is live here until its last use is past IdleTTL plus a margin for
// a use on another replica to reach this one.
// Otherwise pick chooses the revision: a key seen before gets the next
// generation, and a new key gets its first assignment.
// Both go through the syncer's GetOrSet when the syncer shares state with
// peers and supports it, so concurrent requests on different replicas agree.
// A first assignment is coordinated under the key, and a re-pick under a name
// the assignment it replaces determines.
// An assignment GetOrSet returns is reused when it is covered and live.
// Otherwise its replacement goes through GetOrSet too, under a name the
// rejected assignment determines, so replicas that reject it agree on one
// replacement.
// A revision that GetOrSet or a concurrent publish made current is checked
// against covered again, and the key is picked again when it fails.
// Decisions on one key are serialized, and every caller gets the revision the
// table stores.
// Concurrent first requests for a key may all reach GetOrSet, which arbitrates
// between them.
// reused reports that an existing assignment was returned.
// When ctx ends while the request waits for another decision on the shard,
// the request's pick is returned with ctx's error and nothing is stored.
// The returned error is ErrFull, a GetOrSet failure after which the local
// pick is used, ctx's error, or a join of them; the revision is valid in
// every case.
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
	peer, hasPeer := t.peerEntry(syncer, key)
	decide := t.decide[key%Shards]
	if err := decide.lock(ctx); err != nil {
		// Another decision holds the shard past this request's deadline, so
		// the request is served its pick and nothing is stored.
		return pick(), false, err
	}
	setPhase("deciding")
	// An assignment is replaced only once a use on another replica would
	// have reached this one.
	entry, ok := t.current(key, peer, hasPeer, t.now(), t.replaceableAfter())
	if ok && covered(entry.Revision) {
		defer decide.unlock()
		// The use is taken after the callback, which may have been slow.
		now := t.now()
		// A peer's later use is kept, as a merge would keep it.
		entry.UsedAt = max(entry.UsedAt, now.UnixNano())
		stored, err := t.store(key, entry, now, true)
		return stored.Revision, true, err
	}
	revision = pick()
	now := t.now()
	candidate := Entry{Revision: revision, AssignedAt: now.UnixNano(), Replica: t.cfg.Replica, UsedAt: now.UnixNano()}
	if candidate.Revision == "" {
		decide.unlock()
		return "", false, nil
	}
	if ok {
		// A re-pick is one generation above the assignment it replaces.
		candidate.Generation = entry.Generation + 1
	}
	if !coordinates(syncer) {
		defer decide.unlock()
		// The candidate outranks the live entry it replaces, if any, so the
		// table stores it as built.
		// A re-pick replaces an assignment, so it may evict.
		stored, err := t.store(key, candidate, now, ok)
		return stored.Revision, false, err
	}
	name := strconv.FormatUint(key, 16)
	if ok {
		// Replicas that re-pick the same assignment coordinate the
		// replacement under a name it determines, so they agree on one.
		name = replacementName(key, entry)
	} else if !t.hasRoom(key, now) {
		// A new key the table cannot hold is rejected before it reaches the
		// syncer, so it leaves no coordination entry behind.
		// First requests that pass this check together can still find the
		// shard full after GetOrSet, and settle then returns ErrFull.
		decide.unlock()
		return candidate.Revision, false, ErrFull
	}

	// The syncer call runs unlocked, so a slow store does not hold up other
	// keys of the shard.
	decide.unlock()
	setPhase("waiting for GetOrSet")
	// The first call and any replacement share the Timeout.
	callCtx, cancel := context.WithTimeout(ctx, t.cfg.Timeout)
	var coordErr error
	// replaced is the assignment candidate replaces, if any.
	replaced := entry
	for {
		actual, existed, getErr := syncer.GetOrSet(callCtx, t.coordKey, name, candidate)
		first, isEntry := actual.(Entry)
		switch {
		case getErr != nil:
			coordErr = fmt.Errorf("sticky first assignment: %w", getErr)
		case !isEntry:
			coordErr = fmt.Errorf("sticky first assignment: unexpected value %T", actual)
		// The age of another replica's assignment is taken after the call and
		// the coverage check, since either may have been slow.
		case existed && first.Generation == candidate.Generation && covered(first.Revision) && within(first.AssignedAt, t.now(), t.replaceableAfter()):
			// Another replica decided first, and settle records this request's
			// use of its assignment.
			candidate, reused = first, true
		case existed:
			// Another replica's assignment is rejected, and its shard may reach
			// this replica later.
			// The re-pick is one generation above it, as for a local entry, so
			// the late copy cannot win the merge.
			candidate.Generation = first.Generation + 1
			replaced = first
			// Replicas that reject the same assignment coordinate the
			// replacement under a name the rejected assignment determines, so
			// they agree on one replacement.
			name = replacementName(key, first)
			continue
		}
		break
	}
	cancel()

	// A concurrent caller or a publish may have stored an assignment while
	// GetOrSet ran.
	// A live, covered one is reused, since this candidate was built from the
	// state read before the call.
	setPhase("waiting for the shard's decision lock to settle")
	if err := decide.lock(ctx); err != nil {
		// Nothing is stored, but coverage may have changed during GetOrSet,
		// and an uncovered candidate is not served.
		if !covered(candidate.Revision) {
			return pick(), false, errors.Join(err, coordErr)
		}
		return candidate.Revision, reused, errors.Join(err, coordErr)
	}
	defer decide.unlock()
	setPhase("settling")
	return t.settle(key, candidate, replaced, reused, covered, pick, coordErr, ok)
}

// settle stores candidate, a decision built from state read before
// GetOrSet, and returns the revision key gets.
// It runs under the key's decide lock.
// A live, covered assignment stored during GetOrSet, by a concurrent request
// for key or by a publish, is reused instead, unless a live assignment that
// another replica may hold outranks it.
// That is replaced, the assignment candidate was picked to replace, which is
// zero for a first assignment, or candidate itself when reused is set.
// The table entry loses the merge to either, so keeping it would serve another
// revision than the one the replicas converge on.
// A winner that is not covered is picked again one generation above it.
// The returned assignment is used when it is stored, not when candidate was
// built or a callback was called.
// A candidate that lost coverage during GetOrSet is picked again before it
// is stored, and nothing is stored when no revision is covered.
// When the shard filled up during GetOrSet, candidate is returned with
// ErrFull and not stored.
// coordErr is returned with any usable revision.
// held reports that candidate re-picks an assignment this replica held, which
// may evict another entry to be stored.
func (t *Table) settle(
	key uint64,
	candidate Entry,
	replaced Entry,
	reused bool,
	covered func(revision string) bool,
	pick func() string,
	coordErr error,
	held bool,
) (string, bool, error) {
	outranked := func(local Entry) bool {
		if reused && candidate.precedes(local) {
			return true
		}
		// An expired assignment is dropped before any merge, so it outranks
		// nothing.
		return replaced != (Entry{}) && within(replaced.UsedAt, t.now(), t.replaceableAfter()) && replaced.precedes(local)
	}
	if local, ok := t.current(key, Entry{}, false, t.now(), t.replaceableAfter()); ok && !outranked(local) && covered(local.Revision) {
		now := t.now()
		// The store's merge keeps a later use already in the table.
		local.UsedAt = now.UnixNano()
		// key holds an entry, so the store merges into it or takes the slot it
		// frees once idle, and cannot fail.
		stored, _ := t.store(key, local, now, false)
		return stored.Revision, true, coordErr
	}
	if !covered(candidate.Revision) {
		// Coverage changed during GetOrSet, so candidate is picked again
		// before anything is stored.
		revision := pick()
		if revision == "" {
			return "", false, coordErr
		}
		at := t.now().UnixNano()
		candidate = Entry{Revision: revision, Generation: candidate.Generation + 1, AssignedAt: at, Replica: t.cfg.Replica, UsedAt: at}
		reused = false
	}
	now := t.now()
	// A coordinated assignment from another replica keeps its later use.
	candidate.UsedAt = max(candidate.UsedAt, now.UnixNano())
	// A re-pick of a held assignment may evict, as when it is not
	// coordinated.
	stored, err := t.store(key, candidate, now, held)
	if err != nil {
		// The shard filled up during GetOrSet, so nothing is stored.
		return candidate.Revision, reused, errors.Join(err, coordErr)
	}
	// A live, covered local entry was reused above unless replaced or
	// candidate outranks it, and candidate outranks replaced, so a covered
	// stored entry is the candidate itself.
	if covered(stored.Revision) {
		// The use is taken after the callback, which may have been slow.
		now = t.now()
		// The store's merge keeps a later use already in the table.
		stored.UsedAt = now.UnixNano()
		// key was stored just above, so the store merges into it and cannot fail.
		stored, _ = t.store(key, stored, now, false)
		return stored.Revision, reused, coordErr
	}
	revision := pick()
	now = t.now()
	next := Entry{Revision: revision, Generation: stored.Generation + 1, AssignedAt: now.UnixNano(), Replica: t.cfg.Replica, UsedAt: now.UnixNano()}
	if next.Revision == "" {
		return "", false, coordErr
	}
	// key was stored just above, so the store merges into it and cannot fail.
	// The re-pick outranks the stored entry, so it is what the table keeps.
	stored, _ = t.store(key, next, now, false)
	return stored.Revision, false, coordErr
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

// Len returns how many entries this replica holds.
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
// A p2p peer accepts shards only under IDs it sent itself, so the peers'
// shards arrive with their refreshes after this replica's first one.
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
