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
	"unsafe"

	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

// MemoryIndexStats is a snapshot of a memory backend's residency.
type MemoryIndexStats struct {
	// ResidentKeys is the number of request keys held.
	ResidentKeys int
	// ResidentBytes is the backend's estimate of its resident structures.
	ResidentBytes int64
	// EngineMappings is the engine-key map's mapping count.
	EngineMappings int
	// TruncatedEntries is the cumulative count of pods dropped by the
	// per-key pod cap.
	TruncatedEntries int64
}

// Per-structure residency estimates for the in-memory backend: one lruStore
// map entry plus a PodCache and its slice header per key, one EntryRef per
// allocated entry slot, and one mapping with its key slices in the
// engine-key map. The estimates size the resident-bytes gauge, which informs
// capacity sizing; measured heap density, not this gauge, is the memory gate.
// BenchmarkInMemoryResidencyAttribution measured the store's SIEVE node as 32
// bytes less per key than simplelru's entry and list element, and a slice header
// allocated apart from the PodCache as 8 bytes more. It measures 193 bytes for a
// key with one entry, and 149 more for its engine key.
const (
	inMemoryBytesPerKey    = 129
	inMemoryBytesPerEngine = 149
)

// inMemoryBytesPerSlot is the per-slot cost of a PodCache entry: EntryRef
// itself, sized from the type so the estimate cannot drift from it.
var inMemoryBytesPerSlot = int64(unsafe.Sizeof(EntryRef{})) //#nosec G103 -- sizing a resident struct, no pointer arithmetic

// The eviction-cause children are resolved once: WithLabelValues runs a label
// lookup per call, and the capacity path runs it while the store's write lock
// is held.
var (
	evictionsCapacity = metrics.IndexEvictions.WithLabelValues("capacity")
	evictionsClear    = metrics.IndexEvictions.WithLabelValues("clear")
	evictionsEmpty    = metrics.IndexEvictions.WithLabelValues("empty")
)

// Stats returns a snapshot of the index's residency.
func (m *InMemoryIndex) Stats() MemoryIndexStats {
	return MemoryIndexStats{
		ResidentKeys:     m.data.Len(),
		ResidentBytes:    m.residentBytes(),
		EngineMappings:   m.engineMappings.len(),
		TruncatedEntries: m.truncated.Load(),
	}
}

// residentBytes estimates the resident bytes from the key, entry-slot, and
// engine-mapping counts.
func (m *InMemoryIndex) residentBytes() int64 {
	bytes := int64(m.data.Len()) * inMemoryBytesPerKey
	bytes += m.entrySlots.Load() * inMemoryBytesPerSlot
	bytes += int64(m.engineMappings.len()) * inMemoryBytesPerEngine
	return bytes
}

// reportResidency refreshes the residency gauges at the end of a mutating
// call. The gauges inform capacity sizing, so lagging a concurrent mutation
// by one call is fine.
func (m *InMemoryIndex) reportResidency() {
	if m.gaugesLeft {
		return
	}
	metrics.IndexResidentKeys.Set(float64(m.data.Len()))
	metrics.IndexResidentBytes.Set(float64(m.residentBytes()))
}

// LeaveResidencyGauges stops the index from refreshing the residency gauges.
// They are unlabeled, so a process with two in-memory indexes keeps them for
// one. Call it before the index is used.
func (m *InMemoryIndex) LeaveResidencyGauges() {
	m.gaugesLeft = true
}
