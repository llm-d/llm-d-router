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

package kvblock

import (
	"math/bits"
	"slices"
	"sync/atomic"
)

// entrySet is a list of pod entries, least recently added first. Every request key
// that has the same entries in the same order holds the same set: the blocks of a
// prefix are stored and removed together, so an index has far fewer sets than keys.
// A nil set has no entries.
type entrySet struct {
	// entries never changes, so readers use it without a lock.
	entries []EntryRef
	hash    uint64
	// keys counts the request keys that hold the set.
	keys int
	// next is another set with the same hash.
	next *entrySet
}

// list returns the entries of s, which the caller must not modify.
func (s *entrySet) list() []EntryRef {
	if s == nil {
		return nil
	}
	return s.entries
}

// entrySets finds the set of a list of entries. The caller holds InMemoryIndex.mu
// for every method.
type entrySets struct {
	byHash map[uint64]*entrySet
	// count and slots are the number of sets and of the entries in them. They are
	// atomic for InMemoryIndex.residentBytes, which reads them without the lock.
	count, slots atomic.Int64
	// scratch is where a write assembles the entries it looks up.
	scratch []EntryRef
}

func newEntrySets() *entrySets {
	return &entrySets{byHash: make(map[uint64]*entrySet)}
}

// of returns the set with the given entries, which it does not keep. A set that no
// request key takes with hold stays in the table.
func (t *entrySets) of(entries []EntryRef) *entrySet {
	if len(entries) == 0 {
		return nil
	}
	hash := hashEntries(entries)
	for s := t.byHash[hash]; s != nil; s = s.next {
		if slices.EqualFunc(s.entries, entries, func(a, b EntryRef) bool { return a.same(&b) }) {
			return s
		}
	}
	s := &entrySet{entries: slices.Clip(slices.Clone(entries)), hash: hash, next: t.byHash[hash]}
	t.byHash[hash] = s
	t.count.Add(1)
	t.slots.Add(int64(len(s.entries)))
	return s
}

// hold counts a request key that takes s.
func (t *entrySets) hold(s *entrySet) {
	if s != nil {
		s.keys++
	}
}

// release takes back the hold of a request key, and drops the set after the last.
// Readers can still be reading its entries.
func (t *entrySets) release(s *entrySet) {
	if s == nil {
		return
	}
	if s.keys--; s.keys > 0 {
		return
	}
	if head := t.byHash[s.hash]; head != s {
		for head.next != s {
			head = head.next
		}
		head.next = s.next
	} else if s.next != nil {
		t.byHash[s.hash] = s.next
	} else {
		delete(t.byHash, s.hash)
	}
	t.count.Add(-1)
	t.slots.Add(-int64(len(s.entries)))
}

// same reports whether e and o are the same pod entry. Ordinals stand for the names,
// so both must come from the same index.
func (e *EntryRef) same(o *EntryRef) bool {
	return e.PodOrdinal == o.PodOrdinal && e.TierOrdinal == o.TierOrdinal &&
		e.Speculative == o.Speculative && e.HasGroup == o.HasGroup && e.GroupIdx == o.GroupIdx
}

// hashEntries hashes entries in order.
func hashEntries(entries []EntryRef) uint64 {
	const mix = 0x9e3779b97f4a7c15
	h := uint64(len(entries))
	fold := func(v uint64) {
		hi, lo := bits.Mul64(h^v, mix)
		h = hi ^ lo
	}
	for i := range entries {
		e := &entries[i]
		// The interner assigns at most maxInternedTiers tier ordinals, so the flags
		// have bits of their own.
		v := uint64(e.PodOrdinal)<<32 | uint64(e.TierOrdinal)<<2
		if e.Speculative {
			v |= 1
		}
		if e.HasGroup {
			v |= 2
		}
		fold(v)
		fold(uint64(e.GroupIdx)) //#nosec G115 -- hashed, not used as a number
	}
	return h
}
