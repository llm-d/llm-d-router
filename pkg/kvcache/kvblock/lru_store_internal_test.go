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
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func newTestStore(t *testing.T, size int, onEvict func(uint32, *sieveNode)) *lruStore {
	t.Helper()
	if onEvict == nil {
		onEvict = func(uint32, *sieveNode) {}
	}
	s, err := newLRUStore(size, onEvict)
	require.NoError(t, err)
	return s
}

func fullStore(t *testing.T, size int) *lruStore {
	t.Helper()
	s := newTestStore(t, size, nil)
	for i := range size {
		s.Insert(BlockHash(i+1), s.Batch())
	}
	return s
}

// markKeys sets the bit of each present key, as Lookup and WalkKeys do for
// the keys they read.
func markKeys(s *lruStore, keys []BlockHash) {
	for _, k := range keys {
		s.Get(k)
	}
}

func visited(s *lruStore, k BlockHash) bool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.nodes.at(s.slots[k]).state.Load()&visitedBit != 0
}

// keysOf returns the keys from oldest to newest.
func keysOf(s *lruStore) []BlockHash {
	s.mu.RLock()
	defer s.mu.RUnlock()
	var keys []BlockHash
	for slot := s.tail; slot != 0; slot = s.nodes.at(slot).prev {
		keys = append(keys, s.nodes.at(slot).key)
	}
	return keys
}

// A read leaves the insertion order alone and only sets the bit, so the
// order is changed by eviction, not by readers.
func TestLRUStoreMarkKeepsOrder(t *testing.T) {
	s := fullStore(t, 3)
	markKeys(s, []BlockHash{1, 2, 3, 99})
	assert.Equal(t, []BlockHash{1, 2, 3}, keysOf(s))
	for _, k := range []BlockHash{1, 2, 3} {
		assert.True(t, visited(s, k), "key %d", k)
	}
}

// PeekInto does not mark, so a walk marks only the keys it visits.
func TestLRUStorePeekDoesNotMark(t *testing.T) {
	s := fullStore(t, 3)
	got := s.PeekInto([]BlockHash{2, 99}, nil)
	require.Len(t, got, 2)
	assert.NotNil(t, got[0].node)
	assert.Equal(t, nodeRef{}, got[1], "an absent key peeks as zero")
	for _, k := range []BlockHash{1, 2, 3} {
		assert.False(t, visited(s, k), "key %d", k)
	}
	got[0].markVisited()
	assert.True(t, visited(s, 2))
}

// A visited key at the hand keeps its place with its bit cleared, and the
// first unvisited key is evicted instead.
// The hand resumes where it stopped, so a kept key is not reconsidered until
// the hand reaches the head and wraps to the tail.
func TestLRUStoreEvictionSkipsAVisitedKeyOnce(t *testing.T) {
	s := fullStore(t, 3)
	markKeys(s, []BlockHash{1})
	s.Insert(4, s.Batch())
	assert.Equal(t, []BlockHash{1, 3, 4}, keysOf(s), "key 1 keeps its place at the tail")
	assert.False(t, visited(s, 1), "the hand clears the bit")

	// The hand resumes at key 3, past key 1.
	s.Insert(5, s.Batch())
	assert.Equal(t, []BlockHash{1, 4, 5}, keysOf(s))

	// The hand passes the read keys 4 and 5 to the head and wraps to key 1,
	// unread since the hand cleared it.
	markKeys(s, []BlockHash{4, 5})
	s.Insert(6, s.Batch())
	assert.Equal(t, []BlockHash{4, 5, 6}, keysOf(s))
}

// A key read again after the hand cleared it survives the wrap, and a key
// read only once is evicted there.
func TestLRUStoreRereadKeySurvivesTheWrap(t *testing.T) {
	s := fullStore(t, 4)
	markKeys(s, []BlockHash{1, 2})
	s.Insert(5, s.Batch()) // clears 1 and 2, evicts 3
	assert.Equal(t, []BlockHash{1, 2, 4, 5}, keysOf(s))
	markKeys(s, []BlockHash{2, 4, 5})
	s.Insert(6, s.Batch()) // clears 4 and 5, wraps, evicts 1
	assert.Equal(t, []BlockHash{2, 4, 5, 6}, keysOf(s))
	assert.True(t, visited(s, 2), "the hand stopped at key 1, short of key 2")
}

// Only capacity eviction runs onEvict, and removing the node at the hand moves
// the hand to the next newer key.
func TestLRUStoreRemoveAtHand(t *testing.T) {
	var evicted []BlockHash
	s := newTestStore(t, 3, func(_ uint32, n *sieveNode) { evicted = append(evicted, n.key) })
	for k := BlockHash(1); k <= 3; k++ {
		s.Insert(k, s.Batch())
	}
	markKeys(s, []BlockHash{1})
	_, dropped := s.Insert(4, s.Batch()) // clears 1, evicts 2, the hand moves to 3
	require.True(t, dropped)
	require.Equal(t, []BlockHash{2}, evicted)
	require.Equal(t, s.find(3), s.hand)
	s.Remove(s.find(3))
	assert.Equal(t, s.find(4), s.hand, "removing the hand's node moves the hand to the next newer key")
	assert.Zero(t, s.find(3))
	markKeys(s, []BlockHash{4})
	_, dropped = s.Insert(5, s.Batch()) // a free slot, no eviction
	assert.False(t, dropped)
	s.Insert(6, s.Batch()) // clears 4, evicts 5
	assert.Equal(t, []BlockHash{1, 4, 6}, keysOf(s))
	assert.Equal(t, []BlockHash{2, 5}, evicted)
}

// A reader that found a key before it left the store, and before another key took
// its slot, sees no entries and does not mark the other key.
func TestLRUStoreRefDoesNotReachTheNextKeyOfASlot(t *testing.T) {
	s := newTestStore(t, 1, func(_ uint32, n *sieveNode) { n.set.Store(nil) })
	slot, _ := s.Insert(1, s.Batch())
	first := &entrySet{entries: []EntryRef{{PodOrdinal: 1}}}
	s.nodes.at(slot).set.Store(first)
	ref := s.PeekInto([]BlockHash{1}, nil)[0]
	require.Equal(t, first.entries, ref.entries())

	next, _ := s.Insert(2, s.Batch())
	require.Equal(t, slot, next)
	s.nodes.at(slot).set.Store(&entrySet{entries: []EntryRef{{PodOrdinal: 2}}})
	assert.Empty(t, ref.entries())
	ref.markVisited()
	assert.False(t, visited(s, 2))
}

// A key does not start with the visited bit of the key that had its slot.
func TestLRUStoreReusedSlotStartsUnvisited(t *testing.T) {
	s := fullStore(t, 2)
	markKeys(s, []BlockHash{1})
	slot := s.find(1)
	s.Remove(slot)
	reused, _ := s.Insert(3, s.Batch())
	require.Equal(t, slot, reused)
	assert.False(t, visited(s, 3))
}

// Nodes inserted under one keep are not evicted while an older node
// remains, and a batch that fills the store evicts its own oldest node.
func TestLRUStoreKeepProtectsTheBatch(t *testing.T) {
	s := fullStore(t, 4)
	markKeys(s, []BlockHash{1, 2, 4})
	keep := s.Batch()
	s.Insert(5, keep) // clears 1 and 2, evicts 3
	s.Insert(6, keep) // clears 4, skips 5, wraps, evicts 1
	assert.Equal(t, []BlockHash{2, 4, 5, 6}, keysOf(s))

	keep = s.Batch()
	for k := BlockHash(7); k <= 12; k++ {
		s.Insert(k, keep)
	}
	assert.Equal(t, []BlockHash{9, 10, 11, 12}, keysOf(s))
}

// The hand can come to rest on a node of the batch while an older one remains.
func TestLRUStoreKeepMovesTheHandOffTheBatch(t *testing.T) {
	s := fullStore(t, 4)
	markKeys(s, []BlockHash{1})
	keep := s.Batch()
	for k := BlockHash(5); k <= 7; k++ {
		s.Insert(k, keep) // clears 1, evicts 2, 3 and 4, and leaves the hand at 5
	}
	require.Equal(t, []BlockHash{1, 5, 6, 7}, keysOf(s))
	s.Insert(8, keep)
	assert.Equal(t, []BlockHash{5, 6, 7, 8}, keysOf(s))
}

// When every key was read, one insertion clears at most maxSecondChances
// bits and then evicts the key at the hand regardless of its bit.
func TestLRUStoreSecondChanceIsBounded(t *testing.T) {
	size := maxSecondChances + 2
	s := fullStore(t, size)
	all := keysOf(s)
	markKeys(s, all)
	s.Insert(BlockHash(size+1), s.Batch())
	keys := keysOf(s)
	assert.Len(t, keys, size)
	assert.NotContains(t, keys, all[maxSecondChances], "the first key past the bound is evicted")
	assert.Contains(t, keys, all[maxSecondChances+1])
	assert.Contains(t, keys, all[0])
	assert.True(t, visited(s, all[maxSecondChances+1]), "the bound stops the scan before this bit")
}

// When every key was read and the store is smaller than the bound, the hand
// clears every bit in one pass, wraps, and evicts the oldest key.
func TestLRUStoreAllVisitedEvictsAfterOnePass(t *testing.T) {
	s := fullStore(t, 5)
	markKeys(s, keysOf(s))
	s.Insert(6, s.Batch())
	assert.Equal(t, []BlockHash{2, 3, 4, 5, 6}, keysOf(s))
	for _, k := range []BlockHash{2, 3, 4, 5} {
		assert.False(t, visited(s, k), "key %d", k)
	}
}

// A one-key store evicts its only key, visited or not.
func TestLRUStoreSizeOne(t *testing.T) {
	s := fullStore(t, 1)
	markKeys(s, []BlockHash{1})
	s.Insert(2, s.Batch())
	assert.Equal(t, []BlockHash{2}, keysOf(s))
	_, err := newLRUStore(0, nil)
	assert.Error(t, err)
}

// Readers mark keys while a writer inserts and evicts; run with -race.
func TestLRUStoreConcurrentReadersAndWriter(t *testing.T) {
	s := fullStore(t, 64)
	keys := keysOf(s)
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			for range 200 {
				markKeys(s, keys)
				for _, ref := range s.PeekInto(keys, nil) {
					if ref.node != nil {
						ref.markVisited()
					}
				}
			}
		})
	}
	wg.Go(func() {
		for i := range 500 {
			s.Insert(BlockHash(1000+i), s.Batch())
		}
	})
	wg.Wait()
	assert.Equal(t, 64, s.Len())
}
