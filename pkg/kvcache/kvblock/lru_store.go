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
	size    int
	onEvict func(*PodCache)
}

// sieveNode is one key's list element.
// prev points toward head and next toward tail.
// key, value, and the links change only under the store's write lock.
// visited is set by readers under the shared lock and cleared by the hand.
type sieveNode struct {
	key        BlockHash
	value      *PodCache
	prev, next *sieveNode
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

// newLRUStore builds a store of size keys. onEvict, when set, runs for every
// entry the store drops, capacity eviction and Remove alike, with the write
// lock held.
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

// Add inserts key at the head, evicting first when the store is full.
// An existing key keeps its place, takes value, and is marked visited, as a
// read would mark it.
func (s *lruStore) Add(key BlockHash, value *PodCache) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if n, ok := s.nodes[key]; ok {
		n.value = value
		n.markVisited()
		return
	}
	s.insert(key, value)
}

// ContainsOrAdd reports whether key is present and, when it is not, adds
// value. A present key is not marked.
func (s *lruStore) ContainsOrAdd(key BlockHash, value *PodCache) (contains, evicted bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.nodes[key]; ok {
		return true, false
	}
	return false, s.insert(key, value)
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
func (s *lruStore) insert(key BlockHash, value *PodCache) bool {
	evicted := false
	if len(s.nodes) >= s.size {
		s.evict()
		evicted = true
	}
	n := &sieveNode{key: key, value: value, next: s.head}
	if s.head != nil {
		s.head.prev = n
	} else {
		s.tail = n
	}
	s.head = n
	s.nodes[key] = n
	return evicted
}

// evict moves the hand toward the head, clearing visited bits, and drops the
// first unvisited node.
// The hand wraps from the head back to the tail, so the scan ends within one
// pass: every bit it passes is cleared.
// The scan is not bounded below a full pass.
// A bound would leave the hand near the head after a forced eviction, where it
// drops newly inserted keys before their second read.
// Each bit a read sets is cleared at most once, so the scan costs writers no
// more steps in total than readers set bits.
func (s *lruStore) evict() {
	n := s.hand
	if n == nil {
		n = s.tail
	}
	for n.visited.Swap(false) {
		n = n.prev
		if n == nil {
			n = s.tail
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
