// Copyright 2025 The llm-d Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package kvevents

import (
	"sync"

	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

// noGroupIdx is the sentinel groupIdx used in a dedup scope when an event
// carries no KV-cache group. It mirrors the "no group" PodEntry state
// (HasGroup=false), so grouped and ungrouped copies of the same block hash are
// reference-counted independently — matching how the index treats them as
// distinct entries. Real event group indices are non-negative (the engine
// adapters reject a negative group_idx), so this sentinel cannot collide with a
// genuine group.
const noGroupIdx = -1

// noDataParallelRank is the sentinel data-parallel rank used in a dedup scope.
//
// With pod discovery, rank endpoints encode their rank in podIdentifier
// (<address>:<port>/rank-<RankIndex>). Each rank therefore gets its own dedup
// bucket and index entry without a separate rank field. In the deprecated
// global zmqEndpoint mode, ranks share one <address>:<port> identifier and this
// sentinel aggregates reference counts at pod granularity.
const noDataParallelRank = -1

// groupIdxOrNoGroup maps an optional event group index to the dedup-scope int,
// substituting noGroupIdx for an absent group.
func groupIdxOrNoGroup(groupIdx *int) int {
	if groupIdx == nil {
		return noGroupIdx
	}
	return *groupIdx
}

// blockScope identifies the block reference counts that share one index
// eviction identity. Its fields mirror kvblock.PodEntry: podIdentifier (which
// includes the rank suffix for rank endpoints), device tier, KV-cache group,
// and dataParallelRank (see noDataParallelRank).
type blockScope struct {
	podIdentifier    string
	deviceTier       string
	groupIdx         int
	dataParallelRank int
}

// podScope is a blockScope within a single pod's bucket.
type podScope struct {
	deviceTier       string
	groupIdx         int
	dataParallelRank int
}

func (s blockScope) podScope() podScope {
	return podScope{
		deviceTier:       s.deviceTier,
		groupIdx:         s.groupIdx,
		dataParallelRank: s.dataParallelRank,
	}
}

// eventDedupFilter reference-counts BlockStored/BlockRemoved announcements so
// that duplicate removes do not evict a block another announcement still
// references. vLLM's OffloadingConnector legitimately emits such duplicates in
// chunk mode: when a shared prefix is not aligned to the offloaded chunk size,
// two sibling chunks list the same constituent block hash, so the same hash is
// stored and removed more than once on the wire.
//
// The filter mirrors the wire event stream rather than the index state: every
// BlockStored increments the count for its hashes unconditionally (duplicates
// included), and a BlockRemoved only forwards a hash to the index once its
// count returns to zero. Removes for never-seen hashes pass through defensively
// (the index treats an unknown evict as a no-op), and a count never goes
// negative. The index may independently evict an entry (LRU/cost) without a
// wire remove; that only makes the filter's count an over-estimate, which stays
// safe because a suppressed or forwarded evict on an already-absent entry is a
// no-op either way.
//
// Memory footprint: the per-pod map is bounded by the block hashes currently
// outstanding on the wire. Under a correct emitter every announced store is
// matched by a remove when the engine evicts the block (vLLM's offload tracker
// pops on eviction and emits BlockRemoved), so the map tracks the engine's
// offload-pool capacity and drains in steady state; an entry is also reclaimed
// the moment its count returns to zero, and AllBlocksCleared drops a whole pod
// or one tier of it. The only growth paths are lost ZMQ removes or an
// index-internal eviction with no matching wire remove, both of which leave a
// harmless over-estimate (see above) rather than a correctness error. This
// mirrors the bounded-by-the-wire behavior of Dynamo's EventDedupFilter.
// The llm_d_epp_kv_cache_events_dedup_filter_entries gauge sums the counts
// held by every filter, one filter per KV-event pool.
//
// The counts live in one map[uint64]int per (pod, scope), so an entry holds no
// pointers and the garbage collector does not scan the maps that hold them.
//
// It is safe for concurrent use: the single mutex guards the whole cross-pod
// map. The Pool additionally shards work by pod identifier (see Pool.AddTask),
// so a given pod's events are serialized onto one worker and mutex contention
// is low in practice.
type eventDedupFilter struct {
	mu   sync.Mutex
	refs map[string]map[podScope]map[uint64]int // podIdentifier -> scope -> block hash -> reference count
}

func newEventDedupFilter() *eventDedupFilter {
	return &eventDedupFilter{refs: make(map[string]map[podScope]map[uint64]int)}
}

// trackStore records one reference for each stored block hash within scope.
// Duplicate stores intentionally increment the count.
func (f *eventDedupFilter) trackStore(scope blockScope, blockHashes []uint64) {
	if f == nil || len(blockHashes) == 0 {
		return
	}

	f.mu.Lock()
	defer f.mu.Unlock()

	pod := f.refs[scope.podIdentifier]
	if pod == nil {
		pod = make(map[podScope]map[uint64]int)
		f.refs[scope.podIdentifier] = pod
	}
	ps := scope.podScope()
	counts := pod[ps]
	if counts == nil {
		counts = make(map[uint64]int, len(blockHashes))
		pod[ps] = counts
	}
	held := len(counts)
	for _, h := range blockHashes {
		counts[h]++
	}
	addHeldEntries(len(counts) - held)
}

// holds reports whether every page still has a store in this scope.
func (f *eventDedupFilter) holds(scope blockScope, hashes []uint64) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	counts := f.refs[scope.podIdentifier][scope.podScope()]
	for _, hash := range hashes {
		if counts[hash] == 0 {
			return false
		}
	}
	return true
}

// filterRemove decrements the reference count for each removed block hash and
// returns only the hashes that should actually be evicted from the index: a
// hash is forwarded when its count reaches zero, or when it was never tracked
// (defensive pass-through). The returned slice preserves the input order and
// multiplicity. With podWide, the second result holds the hashes whose last
// reference in any scope of the pod this call released.
func (f *eventDedupFilter) filterRemove(
	scope blockScope, blockHashes []uint64, podWide bool,
) (kept, released []uint64) {
	if f == nil || len(blockHashes) == 0 {
		return blockHashes, nil
	}

	f.mu.Lock()
	defer f.mu.Unlock()

	pod := f.refs[scope.podIdentifier]
	ps := scope.podScope()
	counts := pod[ps]
	if counts == nil {
		return blockHashes, nil // unknown pod or scope -> defensive pass-through
	}
	held := len(counts)
	kept = make([]uint64, 0, len(blockHashes))
	for _, h := range blockHashes {
		count, ok := counts[h]
		if !ok || count <= 0 {
			kept = append(kept, h) // never tracked -> defensive pass-through
			continue
		}
		count--
		if count == 0 {
			delete(counts, h)
			kept = append(kept, h) // last reference released -> evict for real
			if podWide && !referenced(pod, h) {
				released = append(released, h)
			}
			continue
		}
		counts[h] = count // still referenced -> suppress this remove
	}
	addHeldEntries(len(counts) - held)
	if len(counts) == 0 {
		delete(pod, ps)
		if len(pod) == 0 {
			delete(f.refs, scope.podIdentifier)
		}
	}
	return kept, released
}

// referenced reports whether any scope of the pod holds a reference to the hash.
func referenced(pod map[podScope]map[uint64]int, hash uint64) bool {
	for _, counts := range pod {
		if counts[hash] > 0 {
			return true
		}
	}
	return false
}

// clear drops all reference counts for a pod. It is invoked on
// AllBlocksCleared, in lockstep with the index's pod-wide eager clear, so the
// filter does not retain stale references after the engine resets its prefix
// cache.
func (f *eventDedupFilter) clear(podIdentifier string) {
	if f == nil {
		return
	}

	f.mu.Lock()
	defer f.mu.Unlock()
	held := 0
	for _, counts := range f.refs[podIdentifier] {
		held += len(counts)
	}
	delete(f.refs, podIdentifier)
	addHeldEntries(-held)
}

// clearTier drops a pod's reference counts on one device tier, in lockstep with
// the index's clear of that tier. With podWide, it returns the hashes that no
// other scope of the pod references.
func (f *eventDedupFilter) clearTier(podIdentifier, deviceTier string, podWide bool) (released []uint64) {
	if f == nil {
		return nil
	}

	f.mu.Lock()
	defer f.mu.Unlock()
	pod := f.refs[podIdentifier]
	var cleared []map[uint64]int
	for ps, counts := range pod {
		if ps.deviceTier == deviceTier {
			cleared = append(cleared, counts)
			delete(pod, ps)
		}
	}
	if len(pod) == 0 {
		delete(f.refs, podIdentifier)
	}
	for _, counts := range cleared {
		addHeldEntries(-len(counts))
		if !podWide {
			continue
		}
		for h := range counts {
			if !referenced(pod, h) {
				released = append(released, h)
			}
		}
	}
	return released
}

// addHeldEntries adds a filter's change in held counts to the gauge. Each
// filter adds its own changes, so the gauge is the total across filters.
func addHeldEntries(delta int) {
	if delta != 0 {
		metrics.DedupFilterEntries.Add(float64(delta))
	}
}
