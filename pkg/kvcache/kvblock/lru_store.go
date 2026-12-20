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
	"sync"

	"github.com/hashicorp/golang-lru/v2/simplelru"
)

// lruStore is the request-key index behind one lock, evicted as a clock over
// LRU insertion order.
// A read only sets each visited key's referenced bit under the shared lock,
// so concurrent readers no longer serialize on moving list elements.
// Eviction gives a referenced key a second chance: its bit is cleared and it
// moves to the front, so a key read since it last reached the tail survives
// one more pass.
// Recency inside a prefix chain becomes approximate: the bits do not record
// the order in which a read visited the chain's keys.
type lruStore struct {
	mu   sync.RWMutex
	lru  *simplelru.LRU[BlockHash, *PodCache]
	size int
}

// maxSecondChances bounds how many referenced keys one insertion may move
// before it evicts the oldest key regardless of its bit.
// Each bit a read sets is cleared at most once, so the scan costs a writer no
// more list moves than the synchronous promotion cost readers, but the bound
// keeps a single insertion from walking a whole index whose keys were all read.
// It covers a walk's cancellation checkpoint (256 keys) several times over, so
// a prompt-sized run of read keys is not evicted by the bound.
const maxSecondChances = 1024

// newLRUStore builds a store of size keys. onEvict, when set, runs for every
// entry the LRU drops: capacity eviction and Remove alike, since the
// underlying callback does not distinguish them.
func newLRUStore(size int, onEvict func(*PodCache)) (*lruStore, error) {
	lru, err := simplelru.NewLRU[BlockHash, *PodCache](size, func(_ BlockHash, pc *PodCache) {
		if onEvict != nil {
			onEvict(pc)
		}
	})
	if err != nil {
		return nil, err
	}
	return &lruStore{lru: lru, size: size}, nil
}

// Get returns the key's cache and marks it referenced.
func (s *lruStore) Get(key BlockHash) (*PodCache, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	pc, ok := s.lru.Peek(key)
	if ok {
		markReferenced(pc)
	}
	return pc, ok
}

// markReferenced sets pc's referenced bit.
// The load first keeps a hot key's cache line shared among readers once the
// bit is already set.
func markReferenced(pc *PodCache) {
	if pc != nil && !pc.referenced.Load() {
		pc.referenced.Store(true)
	}
}

// Peek returns the key's cache without touching recency.
func (s *lruStore) Peek(key BlockHash) (*PodCache, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.lru.Peek(key)
}

// PeekInto appends each key's cache, or nil when absent, to out[:0] under one
// shared acquisition, without touching recency.
func (s *lruStore) PeekInto(keys []BlockHash, out []*PodCache) []*PodCache {
	out = out[:0]
	s.mu.RLock()
	defer s.mu.RUnlock()
	for _, key := range keys {
		pc, _ := s.lru.Peek(key)
		out = append(out, pc)
	}
	return out
}

// Promote marks keys referenced under one shared acquisition.
// Absent keys are skipped.
func (s *lruStore) Promote(keys []BlockHash) {
	if len(keys) == 0 {
		return
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	for _, key := range keys {
		if pc, ok := s.lru.Peek(key); ok {
			markReferenced(pc)
		}
	}
}

// secondChance moves referenced keys from the tail to the front, clearing
// their bits, until the oldest key is unreferenced or the bound is reached.
// It runs before an insertion that will evict, with the write lock held.
func (s *lruStore) secondChance() {
	if s.lru.Len() < s.size {
		return
	}
	for range maxSecondChances {
		key, pc, ok := s.lru.GetOldest()
		if !ok || pc == nil || !pc.referenced.Swap(false) {
			return
		}
		s.lru.Get(key)
	}
}

func (s *lruStore) Add(key BlockHash, value *PodCache) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.lru.Contains(key) {
		s.secondChance()
	}
	s.lru.Add(key, value)
}

// ContainsOrAdd reports whether key is present and, when it is not, adds
// value.
func (s *lruStore) ContainsOrAdd(key BlockHash, value *PodCache) (contains, evicted bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.lru.Contains(key) {
		return true, false
	}
	s.secondChance()
	return false, s.lru.Add(key, value)
}

func (s *lruStore) Remove(key BlockHash) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.lru.Remove(key)
}

func (s *lruStore) Keys() []BlockHash {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.lru.Keys()
}

func (s *lruStore) Len() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.lru.Len()
}
