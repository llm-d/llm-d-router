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

func fullStore(t *testing.T, size int) *lruStore {
	t.Helper()
	s, err := newLRUStore(size, nil)
	require.NoError(t, err)
	for i := range size {
		s.Add(BlockHash(i+1), &PodCache{})
	}
	return s
}

// markKeys sets the bit of each present key, as Lookup and WalkKeys do for
// the keys they read.
func markKeys(s *lruStore, keys []BlockHash) {
	for _, k := range keys {
		if pc, ok := s.Peek(k); ok {
			markReferenced(pc)
		}
	}
}

// A read leaves the insertion order alone and only sets the bit, so the
// order is changed by eviction, not by readers.
func TestLRUStoreMarkKeepsOrder(t *testing.T) {
	s := fullStore(t, 3)
	markKeys(s, []BlockHash{1, 2, 3, 99})
	assert.Equal(t, []BlockHash{1, 2, 3}, s.Keys())
	for _, k := range []BlockHash{1, 2, 3} {
		pc, _ := s.Peek(k)
		assert.True(t, pc.referenced.Load(), "key %d", k)
	}
}

// A referenced key at the tail gets a second chance: its bit is cleared and
// it moves to the front, and the oldest unreferenced key is evicted instead.
func TestLRUStoreEvictionSkipsAReferencedKeyOnce(t *testing.T) {
	s := fullStore(t, 3)
	markKeys(s, []BlockHash{1})
	s.Add(4, &PodCache{})
	assert.Equal(t, []BlockHash{3, 1, 4}, s.Keys())
	pc, _ := s.Peek(1)
	assert.False(t, pc.referenced.Load(), "the second chance clears the bit")

	// Unread since its second chance, key 1 is evicted in its turn.
	s.Add(5, &PodCache{})
	s.Add(6, &PodCache{})
	assert.Equal(t, []BlockHash{4, 5, 6}, s.Keys())
}

// ContainsOrAdd, the insertion path of InMemoryIndex.Add, gives the same
// second chance.
func TestLRUStoreContainsOrAddGivesASecondChance(t *testing.T) {
	s := fullStore(t, 2)
	markKeys(s, []BlockHash{1})
	contains, evicted := s.ContainsOrAdd(3, &PodCache{})
	assert.False(t, contains)
	assert.True(t, evicted)
	assert.Equal(t, []BlockHash{1, 3}, s.Keys())
}

// When every key was read, one insertion moves at most maxSecondChances keys
// and then evicts the oldest regardless of its bit.
func TestLRUStoreSecondChanceIsBounded(t *testing.T) {
	size := maxSecondChances + 2
	s := fullStore(t, size)
	all := s.Keys()
	markKeys(s, all)
	s.Add(BlockHash(size+1), &PodCache{})
	keys := s.Keys()
	assert.Len(t, keys, size)
	assert.NotContains(t, keys, all[maxSecondChances], "the first key past the bound is evicted")
	assert.Contains(t, keys, all[maxSecondChances+1])
	assert.Contains(t, keys, all[0])
}

// Readers mark keys while a writer inserts and evicts; run with -race.
func TestLRUStoreConcurrentReadersAndWriter(t *testing.T) {
	s := fullStore(t, 64)
	keys := s.Keys()
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			for range 200 {
				markKeys(s, keys)
				s.PeekInto(keys, nil)
			}
		})
	}
	wg.Go(func() {
		for i := range 500 {
			s.Add(BlockHash(1000+i), &PodCache{})
		}
	})
	wg.Wait()
	assert.Equal(t, 64, s.Len())
}
