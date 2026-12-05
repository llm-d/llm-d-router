/*
Copyright 2025 The llm-d Authors.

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
	"errors"
	"math"
	"math/rand/v2"
	"sync"
)

const (
	engineKeyTableMinIndex = 16
	noEntry                = int32(-1)
)

// engineKeyTable maps engine keys to their request keys, bounded by entry
// count with least-recently-used eviction. It holds no pointer per entry: at
// SGLang page size 1 every cached token is an engine key, and a pointer-based
// LRU costs about 140 B per key.
//
// Entries live densely in a slab linked into the recency list by int32
// position. index is an open-addressing table with linear probing that holds
// slab position + 1, so 0 marks an empty slot; removal uses backward-shift
// deletion, so there are no tombstones. An interior engine block, whose list
// is one request key followed by EmptyBlockHash, keeps that request key in
// its entry and sets its bit in interior. Any other engine key with more than
// one request key also has its full list in multi.
type engineKeyTable struct {
	mu      sync.Mutex
	size    int
	seed    uint64
	index   []uint32
	entries []engineKeyEntry
	// head is the most recently used entry, tail the least.
	head, tail int32
	// interior has one bit per slab position.
	interior []uint64
	multi    map[BlockHash][]BlockHash
}

type engineKeyEntry struct {
	engineKey  BlockHash
	requestKey BlockHash // last request key; the first for an interior block
	prev, next int32
}

func newEngineKeyTable(size int) (*engineKeyTable, error) {
	if size <= 0 || size > math.MaxInt32 {
		return nil, errors.New("engine key table size must be in [1, MaxInt32]")
	}
	return &engineKeyTable{
		size:  size,
		seed:  rand.Uint64(), //#nosec G404 -- spreads keys across slots, not a secret
		head:  noEntry,
		tail:  noEntry,
		multi: make(map[BlockHash][]BlockHash),
	}, nil
}

// Add maps engineKey to requestKeys and marks it most recently used,
// evicting the least recently used key when the table is full. The table
// retains requestKeys. An empty requestKeys removes engineKey.
func (t *engineKeyTable) Add(engineKey BlockHash, requestKeys []BlockHash) {
	t.mu.Lock()
	defer t.mu.Unlock()

	if len(requestKeys) == 0 {
		t.removeLocked(engineKey)
		return
	}
	if _, pos := t.find(engineKey); pos != noEntry {
		t.setRequestKeys(pos, requestKeys)
		t.moveToFront(pos)
		return
	}

	if len(t.entries) == t.size {
		t.removeLocked(t.entries[t.tail].engineKey)
	}
	if (len(t.entries)+1)*4 > len(t.index)*3 {
		t.growIndex()
	}
	if len(t.entries) == cap(t.entries) {
		grown := make([]engineKeyEntry, len(t.entries), min(max(2*cap(t.entries), engineKeyTableMinIndex), t.size))
		copy(grown, t.entries)
		t.entries = grown
	}

	pos := int32(len(t.entries)) //#nosec G115 -- len(entries) <= size <= MaxInt32
	t.entries = append(t.entries, engineKeyEntry{engineKey: engineKey, prev: noEntry, next: noEntry})
	if int(pos)>>6 == len(t.interior) {
		t.interior = append(t.interior, 0)
	}
	slot, _ := t.find(engineKey)
	t.index[slot] = t.slotValue(engineKey, pos)
	t.pushFront(pos)
	t.setRequestKeys(pos, requestKeys)
}

// Get returns the last of engineKey's request keys, EmptyBlockHash for an
// interior block, and marks it most recently used.
func (t *engineKeyTable) Get(engineKey BlockHash) (BlockHash, bool) {
	t.mu.Lock()
	defer t.mu.Unlock()
	_, pos := t.find(engineKey)
	if pos == noEntry {
		return EmptyBlockHash, false
	}
	t.moveToFront(pos)
	if t.isInterior(pos) {
		return EmptyBlockHash, true
	}
	return t.entries[pos].requestKey, true
}

// Peek returns engineKey's request keys without touching recency.
func (t *engineKeyTable) Peek(engineKey BlockHash) ([]BlockHash, bool) {
	t.mu.Lock()
	defer t.mu.Unlock()
	_, pos := t.find(engineKey)
	if pos == noEntry {
		return nil, false
	}
	if t.isInterior(pos) {
		return []BlockHash{t.entries[pos].requestKey, EmptyBlockHash}, true
	}
	if rks, ok := t.multi[engineKey]; ok {
		return rks, true
	}
	return []BlockHash{t.entries[pos].requestKey}, true
}

// Len returns the number of engine keys held.
func (t *engineKeyTable) Len() int {
	t.mu.Lock()
	defer t.mu.Unlock()
	return len(t.entries)
}

// Remove deletes engineKey and reports whether it was present.
func (t *engineKeyTable) Remove(engineKey BlockHash) bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.removeLocked(engineKey)
}

func (t *engineKeyTable) hash(engineKey BlockHash) uint64 {
	// fmix64 finalizer from MurmurHash3, keyed by a per-table seed.
	x := uint64(engineKey) ^ t.seed
	x ^= x >> 33
	x *= 0xff51afd7ed558ccd
	x ^= x >> 33
	x *= 0xc4ceb9fe1a85ec53
	x ^= x >> 33
	return x
}

func (t *engineKeyTable) home(engineKey BlockHash) int {
	return int(t.hash(engineKey) & uint64(len(t.index)-1)) //#nosec G115 -- masked to a slot index
}

// posMask selects the slab position + 1 in an index slot. The load factor
// keeps position + 1 below len(index), so the bits above the mask are free
// and hold a tag from the upper half of the key's hash. A probe reads the
// slab only for a slot whose tag matches.
func (t *engineKeyTable) posMask() uint32 {
	return uint32(len(t.index) - 1) //#nosec G115 -- len(index) <= 2^32
}

func (t *engineKeyTable) slotValue(engineKey BlockHash, pos int32) uint32 {
	tag := uint32(t.hash(engineKey)>>32) &^ t.posMask() //#nosec G115 -- upper half of the hash
	return tag | uint32(pos+1)                          //#nosec G115 -- pos is a slab position
}

func (t *engineKeyTable) slotPos(v uint32) int32 {
	return int32(v&t.posMask()) - 1 //#nosec G115 -- position + 1 is at most MaxInt32
}

// find returns engineKey's slot and slab position, or the empty slot where it
// would go and noEntry. With no index allocated it returns -1, noEntry.
func (t *engineKeyTable) find(engineKey BlockHash) (int, int32) {
	if len(t.index) == 0 {
		return -1, noEntry
	}
	h := t.hash(engineKey)
	posMask := t.posMask()
	tag := uint32(h>>32) &^ posMask //#nosec G115 -- upper half of the hash
	mask := len(t.index) - 1
	for slot := int(h & uint64(mask)); ; slot = (slot + 1) & mask { //#nosec G115 -- masked to a slot index
		v := t.index[slot]
		if v == 0 {
			return slot, noEntry
		}
		if v&^posMask != tag {
			continue
		}
		if pos := int32(v&posMask) - 1; t.entries[pos].engineKey == engineKey { //#nosec G115 -- position + 1 is at most MaxInt32
			return slot, pos
		}
	}
}

func (t *engineKeyTable) growIndex() {
	t.index = make([]uint32, max(2*len(t.index), engineKeyTableMinIndex))
	mask := len(t.index) - 1
	for i := range t.entries {
		slot := t.home(t.entries[i].engineKey)
		for t.index[slot] != 0 {
			slot = (slot + 1) & mask
		}
		t.index[slot] = t.slotValue(t.entries[i].engineKey, int32(i)) //#nosec G115 -- i < len(entries) <= MaxInt32
	}
}

// setRequestKeys stores a non-empty requestKeys for the entry at pos.
func (t *engineKeyTable) setRequestKeys(pos int32, requestKeys []BlockHash) {
	e := &t.entries[pos]
	last := len(requestKeys) - 1
	interior := last == 1 && requestKeys[1] == EmptyBlockHash
	t.setInterior(pos, interior)
	switch {
	case interior:
		e.requestKey = requestKeys[0]
	case last > 0:
		e.requestKey = requestKeys[last]
		t.multi[e.engineKey] = requestKeys
		return
	default:
		e.requestKey = requestKeys[0]
	}
	if len(t.multi) > 0 {
		delete(t.multi, e.engineKey)
	}
}

func (t *engineKeyTable) isInterior(pos int32) bool {
	return t.interior[pos>>6]&(1<<(pos&63)) != 0
}

func (t *engineKeyTable) setInterior(pos int32, interior bool) {
	if interior {
		t.interior[pos>>6] |= 1 << (pos & 63)
	} else {
		t.interior[pos>>6] &^= 1 << (pos & 63)
	}
}

func (t *engineKeyTable) removeLocked(engineKey BlockHash) bool {
	slot, pos := t.find(engineKey)
	if pos == noEntry {
		return false
	}
	t.deleteSlot(slot)
	t.unlink(pos)
	if len(t.multi) > 0 {
		delete(t.multi, engineKey)
	}

	// Keep the slab dense: move the last entry into the freed position.
	last := int32(len(t.entries) - 1) //#nosec G115 -- len(entries) <= MaxInt32
	if pos != last {
		moved := t.entries[last]
		t.entries[pos] = moved
		t.setInterior(pos, t.isInterior(last))
		if moved.prev != noEntry {
			t.entries[moved.prev].next = pos
		} else {
			t.head = pos
		}
		if moved.next != noEntry {
			t.entries[moved.next].prev = pos
		} else {
			t.tail = pos
		}
		movedSlot, _ := t.find(moved.engineKey)
		t.index[movedSlot] = t.slotValue(moved.engineKey, pos)
	}
	t.entries = t.entries[:last]
	return true
}

// deleteSlot empties slot and shifts later members of its probe run back so
// every remaining key stays reachable from its home slot.
func (t *engineKeyTable) deleteSlot(slot int) {
	mask := len(t.index) - 1
	for next := (slot + 1) & mask; t.index[next] != 0; next = (next + 1) & mask {
		home := t.home(t.entries[t.slotPos(t.index[next])].engineKey)
		// The key at next may fill slot unless its home lies in (slot, next].
		if (next-home)&mask >= (next-slot)&mask {
			t.index[slot] = t.index[next]
			slot = next
		}
	}
	t.index[slot] = 0
}

func (t *engineKeyTable) pushFront(pos int32) {
	t.entries[pos].prev = noEntry
	t.entries[pos].next = t.head
	if t.head != noEntry {
		t.entries[t.head].prev = pos
	}
	t.head = pos
	if t.tail == noEntry {
		t.tail = pos
	}
}

func (t *engineKeyTable) unlink(pos int32) {
	e := &t.entries[pos]
	if e.prev != noEntry {
		t.entries[e.prev].next = e.next
	} else {
		t.head = e.next
	}
	if e.next != noEntry {
		t.entries[e.next].prev = e.prev
	} else {
		t.tail = e.prev
	}
}

func (t *engineKeyTable) moveToFront(pos int32) {
	if t.head == pos {
		return
	}
	t.unlink(pos)
	t.pushFront(pos)
}
