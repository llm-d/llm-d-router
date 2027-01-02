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
	"cmp"
	"errors"
	"slices"
	"sync"
	"sync/atomic"
)

// lruStore is the request-key index, evicted by SIEVE.
// Keys sit in a list in insertion order and are never moved by a read.
// A read only sets the visited bit on each node it already holds, so
// concurrent readers do not serialize on moving list elements.
// Eviction moves a hand from the oldest key toward the newest, clearing the
// visited bits it passes, and evicts the first unvisited key.
// A key read since the hand last passed it survives one more pass, and a key
// read only once stays near the tail, where the next eviction reaches it.
// Recency inside a prefix chain becomes approximate: the bits do not record
// the order in which a read visited the chain's keys.
//
// Writers hold InMemoryIndex.mu for every call, and take mu as well to change the
// list. A method that says so is for them alone and reads without mu.
type lruStore struct {
	mu    sync.RWMutex
	slots map[BlockHash]uint32
	nodes slab[sieveNode]
	head  uint32 // newest
	tail  uint32 // oldest
	hand  uint32 // next eviction candidate; zero starts at tail
	seq   uint64 // sequence number of the next inserted node
	size  int
	// onEvict runs for each node an insertion evicts, before it leaves the list.
	onEvict func(slot uint32, n *sieveNode)
}

// sieveNode is one key's list element with its pod entries. The list links it by
// slot number. prev points toward head and next toward tail.
// key and the links change only under the store's write lock.
type sieveNode struct {
	key BlockHash
	// set is the key's pod entries. A writer that holds InMemoryIndex.mu sets it,
	// and readers load it without a lock.
	set atomic.Pointer[entrySet]
	// state is the node's sequence number shifted left by one bit, and the visited bit.
	// Sequence numbers order nodes by insertion, so they rise from tail to head,
	// and each is given out once, so one that changed tells a reader that the slot
	// went to another key.
	state      atomic.Uint64
	prev, next uint32
	// mapping is the engine mapping the entries are stored under, zero for none, or
	// mixedMappings when they are not all under the same one. The caller of a
	// writer method holds InMemoryIndex.mu for it.
	mapping uint32
}

const visitedBit = 1

func (n *sieveNode) seq() uint64 {
	return n.state.Load() >> 1
}

// nodeRef is a node as a reader found it. The zero value stands for an absent key.
type nodeRef struct {
	node *sieveNode
	seq  uint64
}

// entries returns the pod entries of the key, which the caller must not modify.
// There are none once the key has left the store.
func (r nodeRef) entries() []EntryRef {
	set := r.node.set.Load()
	// The slot's next key takes its sequence number before its entries, so a set
	// loaded before the number was still r.seq belongs to r's key.
	if r.node.seq() != r.seq {
		return nil
	}
	return set.list()
}

// markVisited sets the visited bit, unless the slot has gone to another key.
// The load first keeps a hot key's cache line shared among readers once the
// bit is already set.
func (r nodeRef) markVisited() {
	if unvisited := r.seq << 1; r.node.state.Load() == unvisited {
		r.node.state.CompareAndSwap(unvisited, unvisited|visitedBit)
	}
}

// newLRUStore builds a store of size keys.
func newLRUStore(size int, onEvict func(slot uint32, n *sieveNode)) (*lruStore, error) {
	if size <= 0 {
		return nil, errors.New("must provide a positive size")
	}
	return &lruStore{slots: make(map[BlockHash]uint32), size: min(size, maxSlabSlots), onEvict: onEvict}, nil
}

// refLocked returns the node of key. The caller holds mu or InMemoryIndex.mu.
func (s *lruStore) refLocked(key BlockHash) (nodeRef, bool) {
	slot, ok := s.slots[key]
	if !ok {
		return nodeRef{}, false
	}
	n := s.nodes.at(slot)
	return nodeRef{node: n, seq: n.seq()}, true
}

// Get returns the key's node and marks it visited.
func (s *lruStore) Get(key BlockHash) (nodeRef, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	ref, ok := s.refLocked(key)
	if ok {
		ref.markVisited()
	}
	return ref, ok
}

// PeekInto appends each key's node, or a zero nodeRef when absent, to out[:0]
// under one shared acquisition, without marking any key.
func (s *lruStore) PeekInto(keys []BlockHash, out []nodeRef) []nodeRef {
	out = out[:0]
	s.mu.RLock()
	defer s.mu.RUnlock()
	for _, key := range keys {
		ref, _ := s.refLocked(key)
		out = append(out, ref)
	}
	return out
}

// find returns the slot of key, or zero. It is for writers.
func (s *lruStore) find(key BlockHash) uint32 {
	return s.slots[key]
}

// mark sets the visited bit of the node in slot. It is for writers.
func (s *lruStore) mark(slot uint32) {
	n := s.nodes.at(slot)
	nodeRef{node: n, seq: n.seq()}.markVisited()
}

// Batch returns the sequence number the next inserted node takes.
// Passing it as keep to the insertions of one batch keeps the eviction hand
// off the nodes that batch inserts.
// Otherwise a hand just behind the head could evict the first key of a
// prefix chain while the batch inserts the next one, and a lookup stops at
// the first missing key.
// It is for writers.
func (s *lruStore) Batch() uint64 {
	return s.seq
}

func (s *lruStore) Len() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.slots)
}

// Insert links key, which must be absent, at the head with no entries, evicting
// first when the store is full, and returns its slot and whether it evicted.
// Eviction does not pick a node whose sequence number is at least keep while an
// older node remains.
func (s *lruStore) Insert(key BlockHash, keep uint64) (slot uint32, evicted bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.slots) >= s.size {
		s.evict(keep)
		evicted = true
	}
	slot = s.nodes.take()
	n := s.nodes.at(slot)
	n.key, n.prev, n.next = key, 0, s.head
	n.state.Store(s.seq << 1)
	s.seq++
	if s.head != 0 {
		s.nodes.at(s.head).prev = slot
	} else {
		s.tail = slot
	}
	s.head = slot
	s.slots[key] = slot
	return slot, evicted
}

// Remove drops the node in slot, whose entries must be gone.
func (s *lruStore) Remove(slot uint32) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.drop(slot)
}

// slotRef is a node by slot, with the sequence number that tells whether the slot is
// still that node's.
type slotRef struct {
	seq  uint64
	slot uint32
}

// holding returns the keys that have an entry match selects, from oldest to newest.
// It does not mark them.
func (s *lruStore) holding(match func(*EntryRef) bool) []slotRef {
	var refs []slotRef
	// Keys in adjacent slots mostly have the same entries.
	var last *entrySet
	matched := false
	for from, more := uint32(1), true; more; from += holdingBatch {
		more = s.eachSlot(from, from+holdingBatch, func(slot uint32, n *sieveNode) {
			set := n.set.Load()
			if set == nil {
				return
			}
			if set != last {
				last = set
				matched = slices.ContainsFunc(set.entries, func(e EntryRef) bool { return match(&e) })
			}
			if matched {
				refs = append(refs, slotRef{seq: n.seq(), slot: slot})
			}
		})
	}
	slices.SortFunc(refs, func(a, b slotRef) int { return cmp.Compare(a.seq, b.seq) })
	return refs
}

// holdingBatch is how many slots holding reads under one acquisition of mu, during
// which no key can be inserted.
const holdingBatch = 1024

// eachSlot calls visit for the slots in [from, to) under the shared lock, and reports
// whether the store has slots past them.
func (s *lruStore) eachSlot(from, to uint32, visit func(slot uint32, n *sieveNode)) bool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	for slot := from; slot < to && slot <= s.nodes.used; slot++ {
		visit(slot, s.nodes.at(slot))
	}
	return to <= s.nodes.used
}

// maxSecondChances bounds how many visited bits one eviction may clear before
// it drops the node at the hand regardless of its bit.
// Each bit a read sets is cleared at most once, so the scan costs writers no
// more steps in total than readers set bits.
// The bound keeps a single insertion from walking a whole index whose keys
// were all read while it holds the write lock.
// It covers a walk's cancellation checkpoint (256 keys) several times over, so
// a prompt-sized run of read keys is not evicted by the bound.
const maxSecondChances = 1024

// evict moves the hand toward the head, clearing visited bits, and drops the
// first unvisited node, or the node at the hand once maxSecondChances bits
// were cleared.
// Nodes numbered at least keep form a run at the head; the hand skips it by
// wrapping to the tail, and drops the tail when the whole store is that run.
func (s *lruStore) evict(keep uint64) {
	slot := s.hand
	if slot == 0 || s.nodes.at(slot).seq() >= keep {
		slot = s.tail
	}
	if s.nodes.at(slot).seq() < keep {
		for range maxSecondChances {
			n := s.nodes.at(slot)
			if n.state.And(^uint64(visitedBit))&visitedBit == 0 {
				break
			}
			slot = n.prev
			if slot == 0 || s.nodes.at(slot).seq() >= keep {
				slot = s.tail
			}
		}
	}
	// drop moves the hand off the node to the next newer one, where the next
	// eviction resumes.
	s.hand = slot
	s.onEvict(slot, s.nodes.at(slot))
	s.drop(slot)
}

// drop unlinks the node in slot, moves the hand off it, and frees the slot.
func (s *lruStore) drop(slot uint32) {
	n := s.nodes.at(slot)
	if s.hand == slot {
		s.hand = n.prev
	}
	if n.prev != 0 {
		s.nodes.at(n.prev).next = n.next
	} else {
		s.head = n.next
	}
	if n.next != 0 {
		s.nodes.at(n.next).prev = n.prev
	} else {
		s.tail = n.prev
	}
	delete(s.slots, n.key)
	s.nodes.release(slot)
}
