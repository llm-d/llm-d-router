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

// Per-structure residency estimates for the in-memory backend: a map entry and
// a list node per key, a map entry and a mapping per engine key, and an
// entrySet with its map entry per distinct set of entries, plus one EntryRef per
// entry of that set. Between 700 thousand and 1.4 million keys the heap holds 69
// to 80 bytes per key, 59 to 70 per engine key and 97 to 110 per set, depending on
// how full the maps are. BenchmarkInMemoryResidencyAttribution measures the first
// two. The estimates size the resident-bytes gauge, which informs capacity sizing;
// measured heap density, not this gauge, is the memory gate.
const (
	inMemoryBytesPerKey    = 72
	inMemoryBytesPerEngine = 64
	inMemoryBytesPerSet    = 100
)

// inMemoryBytesPerSlot is the cost of an entry of a set: EntryRef itself, sized
// from the type so the estimate cannot drift from it.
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

// residentBytes estimates the resident bytes from the key, entry-set, entry-slot
// and engine-mapping counts.
func (m *InMemoryIndex) residentBytes() int64 {
	bytes := int64(m.data.Len()) * inMemoryBytesPerKey
	bytes += m.sets.count.Load() * inMemoryBytesPerSet
	bytes += m.sets.slots.Load() * inMemoryBytesPerSlot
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
