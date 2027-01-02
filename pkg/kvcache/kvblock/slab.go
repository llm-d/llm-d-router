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

const (
	slabChunkBits = 8
	slabChunkSize = 1 << slabChunkBits
	// maxSlabSlots is one less than 1<<31, so that a slot number leaves one bit of a
	// uint32 to its holder.
	maxSlabSlots = 1<<31 - 1
)

// slab stores values in chunks and names each by a slot number, so the structures
// linked through it hold 4-byte numbers instead of pointers, and the garbage
// collector sees one object per chunk. Slot 0 is never handed out and stands for
// no value.
//
// A value does not move, so a pointer from at stays valid, but it names another
// value once the slot is released and taken again. Released slots are reused and
// their memory is kept, as a Go map keeps the memory of deleted entries.
type slab[T any] struct {
	chunks []*[slabChunkSize]T
	// used is the highest slot number handed out.
	used uint32
	free []uint32
}

func (s *slab[T]) at(slot uint32) *T {
	return &s.chunks[slot>>slabChunkBits][slot&(slabChunkSize-1)]
}

// take returns a slot. Its value is the one the slot was released with, or zero.
func (s *slab[T]) take() uint32 {
	if n := len(s.free); n > 0 {
		slot := s.free[n-1]
		s.free = s.free[:n-1]
		return slot
	}
	if s.used == maxSlabSlots {
		panic("kvblock: slab is full")
	}
	s.used++
	if int(s.used>>slabChunkBits) == len(s.chunks) {
		s.chunks = append(s.chunks, new([slabChunkSize]T))
	}
	return s.used
}

func (s *slab[T]) release(slot uint32) {
	s.free = append(s.free, slot)
}
