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
	"errors"
	"sync"
	"sync/atomic"
)

// lruStore is the request-key index behind one lock, evicted by SIEVE.
// Keys sit in a list in insertion order and are never moved by a read.
// A read only sets the visited bit on each node it already holds, so
// concurrent readers do not serialize on moving list elements.
// Eviction moves a hand from the oldest key toward the newest, clearing the
// visited bits it passes, and evicts the first unvisited key.
// A key read since the hand last passed it survives one more pass, and a key
// read only once stays near the tail, where the next eviction reaches it.
// Recency inside a prefix chain becomes approximate: the bits do not record
// the order in which a read visited the chain's keys.
type lruStore struct {
	mu      sync.RWMutex
	nodes   map[BlockHash]*sieveNode
	head    *sieveNode // newest
	tail    *sieveNode // oldest
	hand    *sieveNode // next eviction candidate; nil starts at tail
	seq     uint64     // sequence number of the next inserted node
	size    int
	onEvict func(*PodCache)
}

// sieveNode is one key's list element.
// prev points toward head and next toward tail.
// key, value, seq, and the links change only under the store's write lock.
// visited is set by readers under the shared lock and cleared by the hand.
// seq orders nodes by insertion, so it rises from tail to head.
type sieveNode struct {
	key        BlockHash
	value      *PodCache
	prev, next *sieveNode
	seq        uint64
	visited    atomic.Bool
}

// markVisited sets n's visited bit.
// The load first keeps a hot key's cache line shared among readers once the
// bit is already set.
func (n *sieveNode) markVisited() {
	if n != nil && !n.visited.Load() {
		n.visited.Store(true)
	}
}

// peeked is a key's cache as PeekInto found it, with the node a caller marks
// once it reads the cache.
// pc is copied under the shared lock, so the caller never reads node fields
// that a writer may change.
type peeked struct {
	pc   *PodCache
	node *sieveNode
}

// newLRUStore builds a store of size keys.
// onEvict, when set, runs for every entry the store drops, capacity eviction
// and Remove alike, with the write lock held.
func newLRUStore(size int, onEvict func(*PodCache)) (*lruStore, error) {
	if size <= 0 {
		return nil, errors.New("must provide a positive size")
	}
	return &lruStore{nodes: make(map[BlockHash]*sieveNode), size: size, onEvict: onEvict}, nil
}

// Get returns the key's cache and marks it visited.
func (s *lruStore) Get(key BlockHash) (*PodCache, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	n, ok := s.nodes[key]
	if !ok {
		return nil, false
	}
	n.markVisited()
	return n.value, true
}

// Peek returns the key's cache without marking it.
func (s *lruStore) Peek(key BlockHash) (*PodCache, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	n, ok := s.nodes[key]
	if !ok {
		return nil, false
	}
	return n.value, true
}

// PeekInto appends each key's cache and node, or a zero peeked when absent, to
// out[:0] under one shared acquisition, without marking any key.
func (s *lruStore) PeekInto(keys []BlockHash, out []peeked) []peeked {
	out = out[:0]
	s.mu.RLock()
	defer s.mu.RUnlock()
	for _, key := range keys {
		var p peeked
		if n, ok := s.nodes[key]; ok {
			p = peeked{pc: n.value, node: n}
		}
		out = append(out, p)
	}
	return out
}

// Batch returns the sequence number the next inserted node takes.
// Passing it as keep to the insertions of one batch keeps the eviction hand
// off the nodes that batch inserts.
// Otherwise a hand just behind the head could evict the first key of a
// prefix chain while the batch inserts the next one, and a lookup stops at
// the first missing key.
func (s *lruStore) Batch() uint64 {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.seq
}

// Add inserts key at the head, evicting first when the store is full.
// Eviction does not pick a node whose seq is at least keep while an older
// node remains.
// An existing key keeps its place, takes value, and is marked visited, as a
// read would mark it.
func (s *lruStore) Add(key BlockHash, value *PodCache, keep uint64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if n, ok := s.nodes[key]; ok {
		n.value = value
		n.markVisited()
		return
	}
	s.insert(key, value, keep)
}

// ContainsOrAdd reports whether key is present and, when it is not, adds
// value as Add does.
// A present key is not marked.
func (s *lruStore) ContainsOrAdd(key BlockHash, value *PodCache, keep uint64) (contains, evicted bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.nodes[key]; ok {
		return true, false
	}
	return false, s.insert(key, value, keep)
}

func (s *lruStore) Remove(key BlockHash) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	n, ok := s.nodes[key]
	if !ok {
		return false
	}
	s.drop(n)
	return true
}

// Keys returns the keys from oldest to newest.
func (s *lruStore) Keys() []BlockHash {
	s.mu.RLock()
	defer s.mu.RUnlock()
	keys := make([]BlockHash, 0, len(s.nodes))
	for n := s.tail; n != nil; n = n.prev {
		keys = append(keys, n.key)
	}
	return keys
}

func (s *lruStore) Len() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.nodes)
}

// insert links a new node at the head and reports whether it evicted.
// The caller holds the write lock and has checked that key is absent.
func (s *lruStore) insert(key BlockHash, value *PodCache, keep uint64) bool {
	evicted := false
	if len(s.nodes) >= s.size {
		s.evict(keep)
		evicted = true
	}
	n := &sieveNode{key: key, value: value, next: s.head, seq: s.seq}
	s.seq++
	if s.head != nil {
		s.head.prev = n
	} else {
		s.tail = n
	}
	s.head = n
	s.nodes[key] = n
	return evicted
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
// Nodes with seq at least keep form a run at the head; the hand skips it by
// wrapping to the tail, and drops the tail when the whole store is that run.
func (s *lruStore) evict(keep uint64) {
	n := s.hand
	if n == nil || n.seq >= keep {
		n = s.tail
	}
	if n.seq < keep {
		for range maxSecondChances {
			if !n.visited.Swap(false) {
				break
			}
			n = n.prev
			if n == nil || n.seq >= keep {
				n = s.tail
			}
		}
	}
	// drop moves the hand off n to the next newer node, where the next
	// eviction resumes.
	s.hand = n
	s.drop(n)
}

// drop unlinks n, moves the hand off it, and runs onEvict.
func (s *lruStore) drop(n *sieveNode) {
	if s.hand == n {
		s.hand = n.prev
	}
	if n.prev != nil {
		n.prev.next = n.next
	} else {
		s.head = n.next
	}
	if n.next != nil {
		n.next.prev = n.prev
	} else {
		s.tail = n.prev
	}
	n.prev, n.next = nil, nil
	delete(s.nodes, n.key)
	if s.onEvict != nil {
		s.onEvict(n.value)
	}
}
