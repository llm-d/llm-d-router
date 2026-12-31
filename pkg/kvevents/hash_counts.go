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

package kvevents

import (
	"math"
	"math/bits"
	"math/rand/v2"
)

// hashCounts counts references to block hashes. It is an open-addressed table with 9
// bytes per slot, for the hash and the count. A Go map takes about 31 bytes per hash,
// whatever the type of the count.
type hashCounts struct {
	// whole holds every hash until it has to grow past wholeHashes of them. From then
	// on segments holds them, by the leading bits of the mixed hash, so that growing
	// the table moves the hashes of one segment and not all of them.
	whole    hashSegment
	segments *[hashSegments]hashSegment
	held     int
	// extra counts the references of a hash after the first maxSlotCount.
	extra map[uint64]int
}

const (
	hashSegmentBits = 6
	hashSegments    = 1 << hashSegmentBits
	wholeHashes     = 512
	hashMinSlots    = 8
	maxSlotCount    = math.MaxUint8
)

// hashSegment is a table with linear probing. At least a fifth of its slots are empty.
type hashSegment struct {
	hashes []uint64
	// counts holds the references of each slot's hash, zero for an empty slot.
	counts []uint8
	used   int
}

// hashSeed makes the slots of the hashes differ between processes.
var hashSeed = rand.Uint64() //#nosec G404 -- spreads hashes over slots, not a secret

// mixHash spreads hashes that an engine numbers in sequence, or that differ in few bits.
func mixHash(hash uint64) uint64 {
	hi, lo := bits.Mul64(hash^hashSeed, 0x9e3779b97f4a7c15)
	return hi ^ lo
}

// segment returns the segment of a mixed hash.
func (c *hashCounts) segment(mixed uint64) *hashSegment {
	if c.segments == nil {
		return &c.whole
	}
	return &c.segments[mixed>>(64-hashSegmentBits)]
}

// home returns the slot where the probe for a mixed hash starts.
func (s *hashSegment) home(mixed uint64) int {
	hi, _ := bits.Mul64(mixed<<hashSegmentBits, uint64(len(s.hashes)))
	return int(hi) //#nosec G115 -- less than len(s.hashes)
}

func (s *hashSegment) after(slot int) int {
	if slot++; slot < len(s.hashes) {
		return slot
	}
	return 0
}

// find returns the slot that holds a hash, or the empty slot where the probe for it
// ends. A segment without slots holds nothing.
func (s *hashSegment) find(hash, mixed uint64) (slot int, found bool) {
	if len(s.hashes) == 0 {
		return 0, false
	}
	slot = s.home(mixed)
	for s.counts[slot] != 0 {
		if s.hashes[slot] == hash {
			return slot, true
		}
		slot = s.after(slot)
	}
	return slot, false
}

// add counts a reference to a hash.
func (c *hashCounts) add(hash uint64) {
	mixed := mixHash(hash)
	s := c.segment(mixed)
	slot, found := s.find(hash, mixed)
	if found {
		if s.counts[slot] < maxSlotCount {
			s.counts[slot]++
			return
		}
		if c.extra == nil {
			c.extra = make(map[uint64]int)
		}
		c.extra[hash]++
		return
	}
	c.held++
	if !s.full() {
		s.hashes[slot], s.counts[slot] = hash, 1
		s.used++
		return
	}
	if c.segments == nil && s.used >= wholeHashes {
		c.split()
		s = c.segment(mixed)
	}
	s.insert(hash, mixed, 1)
}

// split moves the hashes of whole to segments.
func (c *hashCounts) split() {
	whole := c.whole
	c.whole, c.segments = hashSegment{}, new([hashSegments]hashSegment)
	for i, count := range whole.counts {
		if count != 0 {
			mixed := mixHash(whole.hashes[i])
			c.segment(mixed).insert(whole.hashes[i], mixed, count)
		}
	}
}

// full reports whether one more hash takes the segment past its load.
func (s *hashSegment) full() bool {
	return (s.used+1)*5 > len(s.hashes)*4
}

// insert adds a hash that the segment does not hold.
func (s *hashSegment) insert(hash, mixed uint64, count uint8) {
	if s.full() {
		s.grow()
	}
	slot, _ := s.find(hash, mixed)
	s.hashes[slot], s.counts[slot] = hash, count
	s.used++
}

// grow makes the segment half again as large.
func (s *hashSegment) grow() {
	old := *s
	n := max(hashMinSlots, len(old.hashes)+len(old.hashes)/2)
	s.hashes, s.counts = make([]uint64, n), make([]uint8, n)
	for i, count := range old.counts {
		if count != 0 {
			slot, _ := s.find(old.hashes[i], mixHash(old.hashes[i]))
			s.hashes[slot], s.counts[slot] = old.hashes[i], count
		}
	}
}

// holds reports whether a hash has a reference.
func (c *hashCounts) holds(hash uint64) bool {
	if c == nil {
		return false
	}
	mixed := mixHash(hash)
	_, found := c.segment(mixed).find(hash, mixed)
	return found
}

// remove takes back a reference to a hash. held is not set when it had none, and last
// is set when this was the only one.
func (c *hashCounts) remove(hash uint64) (held, last bool) {
	mixed := mixHash(hash)
	s := c.segment(mixed)
	slot, found := s.find(hash, mixed)
	if !found {
		return false, false
	}
	switch s.counts[slot] {
	case 1:
		s.clear(slot)
		c.held--
		return true, true
	case maxSlotCount:
		if extra := c.extra[hash]; extra > 1 {
			c.extra[hash] = extra - 1
			return true, false
		} else if extra == 1 {
			delete(c.extra, hash)
			return true, false
		}
	}
	s.counts[slot]--
	return true, false
}

// clear empties a slot, and moves later hashes of the probe run back so that a probe
// for one of them does not end at an empty slot.
func (s *hashSegment) clear(empty int) {
	for slot := s.after(empty); s.counts[slot] != 0; slot = s.after(slot) {
		home := s.home(mixHash(s.hashes[slot]))
		// The hash stays when its home is after the empty slot, up to its own.
		stays := empty < home && home <= slot
		if slot < empty {
			stays = empty < home || home <= slot
		}
		if !stays {
			s.hashes[empty], s.counts[empty] = s.hashes[slot], s.counts[slot]
			empty = slot
		}
	}
	s.counts[empty] = 0
	s.used--
}

// len returns the number of hashes with a reference.
func (c *hashCounts) len() int {
	return c.held
}

// all calls yield for each hash with a reference.
func (c *hashCounts) all(yield func(hash uint64) bool) {
	if c.segments == nil {
		c.whole.all(yield)
		return
	}
	for i := range c.segments {
		if !c.segments[i].all(yield) {
			return
		}
	}
}

func (s *hashSegment) all(yield func(hash uint64) bool) bool {
	for slot, count := range s.counts {
		if count != 0 && !yield(s.hashes[slot]) {
			return false
		}
	}
	return true
}
