/*
Copyright 2025 The llm-d Authors.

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
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"k8s.io/apimachinery/pkg/util/sets"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/collections"
	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

const (
	// defaultInMemoryIndexSize caps the index by entry count, not memory: the
	// underlying LRU evicts on count and has no notion of byte cost. To size
	// Size against available memory, estimate per-entry cost as roughly
	// PodCacheSize pod entries times the PodIdentifier and DeviceTier string
	// lengths, plus map/LRU bookkeeping overhead, and divide the memory budget
	// by that. CostAwareMemoryIndex tracks actual byte cost per entry and
	// evicts against a configured memory budget directly; prefer it when the
	// workload's per-entry size is hard to predict up front.
	defaultInMemoryIndexSize = 1e8
	defaultPodsPerKey        = 10 // number of pods per key
)

// InMemoryIndexConfig holds the configuration for the InMemoryIndex.
type InMemoryIndexConfig struct {
	// Size is the maximum number of keys that can be stored in the index. It
	// bounds entry count, not memory; see defaultInMemoryIndexSize for sizing
	// it against available memory. The index can hold more engine keys than this,
	// because it keeps those that its pod entries were stored under.
	Size int `json:"size"`
	// PodCacheSize is the maximum number of pod entries per key.
	// A non-positive value selects defaultPodsPerKey.
	PodCacheSize int `json:"podCacheSize"`
}

// DefaultInMemoryIndexConfig returns a default configuration for the InMemoryIndex.
func DefaultInMemoryIndexConfig() *InMemoryIndexConfig {
	return &InMemoryIndexConfig{
		Size:         defaultInMemoryIndexSize,
		PodCacheSize: defaultPodsPerKey,
	}
}

// NewInMemoryIndex creates a new InMemoryIndex instance.
func NewInMemoryIndex(cfg *InMemoryIndexConfig) (*InMemoryIndex, error) {
	if cfg == nil {
		cfg = DefaultInMemoryIndexConfig()
	}
	podCacheSize := cfg.PodCacheSize
	if podCacheSize <= 0 {
		podCacheSize = defaultPodsPerKey
	}

	m := &InMemoryIndex{
		engineMappings: newEngineMappings(cfg.Size),
		podCacheSize:   podCacheSize,
		pods:           newInterner(maxInternedPods),
		tiers:          newInterner(maxInternedTiers),
	}
	cache, err := newLRUStore(cfg.Size, m.onKeyEvicted)
	if err != nil {
		return nil, fmt.Errorf("failed to initialize in-memory index: %w", err)
	}
	m.data = cache
	return m, nil
}

// cancellationCheckMask paces context-cancellation checks in loops over
// request keys: positions where idx&mask == 0 poll ctx.Err().
const cancellationCheckMask = 255

// maxInternedPods and maxInternedTiers cap the distinct pod identifiers and
// device tiers an index assigns ordinals to over its lifetime.
const (
	maxInternedPods  = 1 << 20
	maxInternedTiers = 1 << 12
)

// errIndexCardinality reports an Add whose entries would exceed a cap.
var errIndexCardinality = errors.New("index cardinality limit reached")

// InMemoryIndex is an in-memory implementation of the Index interface.
type InMemoryIndex struct {
	// mu orders Add's engine key mapping writes and pod entry inserts against the
	// removal of an emptied request key and of an engine key mapping whose request
	// keys are all empty. Add takes it also when engineKeys is nil. Lookup does not
	// take it.
	mu sync.Mutex
	// data holds the mapping of requestKeys to sets of pod identifiers.
	data *lruStore
	// engineMappings holds the mapping of engineKeys to requestKeys.
	engineMappings *engineMappings
	// podCacheSize is the maximum number of pod entries per key.
	podCacheSize int
	// pods and tiers assign the ordinals EntryRef carries. Neither is
	// reclaimed when entries leave the index: pod identifiers are endpoint
	// address:port values, bounded by the pod network's address space, and
	// tiers are the engine-reported names. Each is capped, and an Add past
	// a cap fails rather than admitting an entry that cannot be matched.
	pods  *interner
	tiers *interner
	// entries is the live entry count across every resident key, entrySlots
	// the sum of the PodCache entry-slice capacities, which tracks allocated
	// heap, and truncated the cumulative per-key pod-cap drops. All three feed
	// the residency gauges and Stats.
	entries    atomic.Int64
	entrySlots atomic.Int64
	truncated  atomic.Int64
	// gaugesLeft is set by LeaveResidencyGauges.
	gaugesLeft bool
}

// onKeyEvicted accounts a main-store LRU eviction. Remove fires the same
// callback for keys the backend removes deliberately, but those are emptied
// first, so a non-empty cache here is a capacity eviction. The cache is
// drained under its own lock, so an Evict or Clear that peeked it
// concurrently cannot subtract the same entries here and in removeAll.
func (m *InMemoryIndex) onKeyEvicted(pc *PodCache) {
	if pc == nil {
		return
	}
	entries := pc.drain()
	if len(entries) == 0 {
		return
	}
	m.entries.Add(-int64(len(entries)))
	m.entrySlots.Add(-int64(cap(entries)))
	evictionsCapacity.Inc()
	// Add evicted the key. It holds mu, and settles the mappings before it is done.
	for i := range entries {
		m.engineMappings.release(entries[i].mapping)
	}
}

var _ Index = &InMemoryIndex{}

// PodCache holds one request key's pod entries in LRU order (least recent
// first), bounded by the index's podCacheSize. A write builds a new slice and
// publishes it, so readers load the entries without a lock and a loaded slice
// never changes. At per-key pod counts the linear slice operations are cheaper
// than a map-backed LRU, and iteration allocates nothing.
type PodCache struct {
	// mu serializes writers.
	mu sync.Mutex
	// entries is the published slice, ordered least recently added first. It
	// is nil when the cache is empty.
	entries atomic.Pointer[[]EntryRef]
}

// load returns the published entries, which the caller must not modify.
func (pc *PodCache) load() []EntryRef {
	if entries := pc.entries.Load(); entries != nil {
		return *entries
	}
	return nil
}

// publish makes entries, which must not change afterwards, the slice readers
// load. It returns the change in allocated entry slots. pc.mu must be held.
func (pc *PodCache) publish(entries []EntryRef) (slots int) {
	before := cap(pc.load())
	if len(entries) == 0 {
		pc.entries.Store(nil)
		return -before
	}
	next := entries // escapes instead of the parameter, so an empty publish allocates nothing
	pc.entries.Store(&next)
	return cap(next) - before
}

// addAll inserts records with LRU semantics: an existing entry refreshes its
// recency, a new entry appends, and overflow evicts the entry overflowVictim
// selects. capacity bounds the entry count; a non-positive capacity leaves it
// unbounded. The entries are stored under mapping. When it is nil, an existing
// entry keeps the one it has. It returns the entry-count change, the
// count of pods dropped by the capacity bound, and the change in allocated entry
// slots. The caller holds the index's mu, for the holds on table's mappings.
func (pc *PodCache) addAll(recs []EntryRef, capacity int, mapping *engineMapping, table *engineMappings) (delta, truncated, slots int) {
	pc.mu.Lock()
	defer pc.mu.Unlock()
	entries, changed := pc.load(), false
	for _, rec := range recs {
		drop := indexOf(entries, rec)
		rec.mapping = mapping
		switch {
		case drop >= 0:
			if mapping == nil {
				rec.mapping = entries[drop].mapping
			}
			if drop == len(entries)-1 && rec.mapping == entries[drop].mapping {
				continue // rec is the most recent entry already
			}
		case capacity > 0 && len(entries) >= capacity:
			if drop = overflowVictim(entries, rec.Speculative); drop < 0 {
				continue
			}
			truncated++
		default:
			drop = len(entries)
			delta++
		}
		var old *engineMapping
		if drop < len(entries) {
			old = entries[drop].mapping
		}
		if old != rec.mapping {
			table.hold(rec.mapping)
			table.release(old)
		}
		entries, changed = withLast(entries, drop, rec), true
	}
	if changed {
		slots = pc.publish(entries)
	}
	return delta, truncated, slots
}

// indexOf returns the position of entry, or -1.
func indexOf(entries []EntryRef, entry EntryRef) int {
	for i := range entries {
		if entries[i].sameEntry(entry) {
			return i
		}
	}
	return -1
}

// withLast returns a copy of entries that ends in rec and leaves out the entry
// at drop. A drop of len(entries) leaves out none.
func withLast(entries []EntryRef, drop int, rec EntryRef) []EntryRef {
	rest := entries[min(drop+1, len(entries)):]
	next := make([]EntryRef, 0, drop+len(rest)+1)
	next = append(next, entries[:drop]...)
	next = append(next, rest...)
	return append(next, rec)
}

// drain empties the cache and returns the entries it held.
// Called only from the store's eviction callback, after the key left the
// store, to keep the entry counters exact across a concurrent removeAll.
func (pc *PodCache) drain() []EntryRef {
	pc.mu.Lock()
	defer pc.mu.Unlock()
	published := pc.load()
	pc.publish(nil)
	return published
}

// overflowVictim returns the position of the entry a new record replaces in a
// full cache, or -1 when the record is dropped. The least recent speculative
// entry goes first. With none left, a confirmed record replaces the least
// recent entry and a speculative record is dropped: a speculative entry
// expires with its lease, while an engine announces a cached block once, so
// an evicted confirmed entry stays out of the index.
func overflowVictim(entries []EntryRef, speculative bool) int {
	for i := range entries {
		if entries[i].Speculative {
			return i
		}
	}
	if speculative {
		return -1
	}
	return 0
}

// removeAll deletes the given entries and appends their mappings to released. It
// returns how many it removed, the change in allocated entry slots, and whether
// the cache is empty afterwards.
func (pc *PodCache) removeAll(entries []EntryRef, released *[]*engineMapping) (removed, slots int, empty bool) {
	pc.mu.Lock()
	defer pc.mu.Unlock()
	published := pc.load()
	for i := range published {
		if slices.ContainsFunc(entries, published[i].sameEntry) {
			removed++
		}
	}
	if removed > 0 {
		kept := make([]EntryRef, 0, len(published)-removed)
		for i := range published {
			if !slices.ContainsFunc(entries, published[i].sameEntry) {
				kept = append(kept, published[i])
			} else if published[i].mapping != nil {
				*released = append(*released, published[i].mapping)
			}
		}
		slots = pc.publish(kept)
	}
	return removed, slots, removed == len(published)
}

// size returns the number of entries.
func (pc *PodCache) size() int {
	return len(pc.load())
}

// filteredEntries returns pc's entries whose PodOrdinal is in allowedOrdinals
// (all entries when hasFilter is false) plus the unfiltered entry count.
// Names are resolved through the index's interners, each loaded once per call
// after the entries: Add assigns an ordinal before it publishes the entry that
// carries it, so the loaded slices cover every ordinal the entries hold.
func (m *InMemoryIndex) filteredEntries(pc *PodCache, allowedOrdinals []uint32, hasFilter bool) (filtered []PodEntry, total int) {
	entries := pc.load()
	total = len(entries)
	if total == 0 {
		return nil, 0
	}
	pods, tiers := *m.pods.names.Load(), *m.tiers.names.Load()
	if !hasFilter {
		filtered = make([]PodEntry, 0, total)
	}

	for i := range entries {
		ref := &entries[i]
		if hasFilter {
			if _, ok := slices.BinarySearch(allowedOrdinals, ref.PodOrdinal); !ok {
				continue
			}
		}
		filtered = append(filtered, PodEntry{
			PodIdentifier: pods[ref.PodOrdinal],
			DeviceTier:    tiers[ref.TierOrdinal],
			EntryAttrs:    ref.EntryAttrs,
		})
	}
	return filtered, total
}

// matching returns the entries belonging to podOrdinal.
func (pc *PodCache) matching(podOrdinal uint32) []EntryRef {
	entries := pc.load()
	var matched []EntryRef
	for i := range entries {
		if entries[i].PodOrdinal == podOrdinal {
			matched = append(matched, entries[i])
		}
	}
	return matched
}

// lookupRecords returns the records of the entries whose pod and tier were
// assigned ordinals, without assigning any.
func (m *InMemoryIndex) lookupRecords(entries []PodEntry) []EntryRef {
	m.pods.mu.Lock()
	defer m.pods.mu.Unlock()
	m.tiers.mu.Lock()
	defer m.tiers.mu.Unlock()

	records := make([]EntryRef, 0, len(entries))
	for _, entry := range entries {
		pod, ok := m.pods.lookupLocked(entry.PodIdentifier)
		if !ok {
			continue
		}
		tier, ok := m.tiers.lookupLocked(entry.DeviceTier)
		if !ok {
			continue
		}
		records = append(records, EntryRef{
			EntryAttrs:  entry.EntryAttrs,
			PodOrdinal:  pod,
			TierOrdinal: tier,
		})
	}
	return records
}

// internRecords pairs each entry with its pod and tier ordinals. A batch is
// assigned all or nothing: when its new pods or tiers would exceed a cap, no
// ordinal is consumed and the error names the cap.
func (m *InMemoryIndex) internRecords(entries []PodEntry) ([]EntryRef, error) {
	m.pods.mu.Lock()
	defer m.pods.mu.Unlock()
	m.tiers.mu.Lock()
	defer m.tiers.mu.Unlock()

	if !m.pods.fitsLocked(func(yield func(string)) {
		for i := range entries {
			yield(entries[i].PodIdentifier)
		}
	}) {
		return nil, fmt.Errorf("%w: %d pod identifiers", errIndexCardinality, maxInternedPods)
	}
	if !m.tiers.fitsLocked(func(yield func(string)) {
		for i := range entries {
			yield(entries[i].DeviceTier)
		}
	}) {
		return nil, fmt.Errorf("%w: %d device tiers", errIndexCardinality, maxInternedTiers)
	}

	records := make([]EntryRef, len(entries))
	for i, entry := range entries {
		records[i] = EntryRef{
			EntryAttrs:  entry.EntryAttrs,
			PodOrdinal:  m.pods.internLocked(entry.PodIdentifier),
			TierOrdinal: m.tiers.internLocked(entry.DeviceTier),
		}
	}
	return records, nil
}

// Lookup receives a list of requestKeys and a set of pod identifiers,
// and retrieves the filtered pods associated with those keys.
// The filtering is done based on the pod identifiers provided.
// If the podIdentifierSet is empty, all pods are returned.
//
// It returns:
// 1. A map where the keys are those in (1) and the values are pod-identifiers.
// 2. An error if any occurred during the operation.
//
// For non-empty requestKeys, Lookup uses WalkKeys' cancellation checkpoints
// and marks keys visited as WalkKeys does.
// It retains Lookup's empty-input error.
func (m *InMemoryIndex) Lookup(ctx context.Context, requestKeys []BlockHash,
	podIdentifierSet sets.Set[string],
) (map[BlockHash][]PodEntry, error) {
	if len(requestKeys) == 0 {
		return nil, fmt.Errorf("no requestKeys provided for lookup")
	}

	traceLogger := log.FromContext(ctx).V(logging.TRACE).WithName("kvblock.InMemoryIndex.Lookup")

	// Resolve the filter once: comparing ordinals avoids a name lookup per
	// entry. A name the index has not interned has no entries to match.
	hasFilter := podIdentifierSet.Len() > 0
	var allowedOrdinals []uint32
	if hasFilter {
		allowedOrdinals = make([]uint32, 0, podIdentifierSet.Len())
		m.pods.mu.Lock()
		for name := range podIdentifierSet {
			if ordinal, ok := m.pods.lookupLocked(name); ok {
				allowedOrdinals = append(allowedOrdinals, ordinal)
			}
		}
		m.pods.mu.Unlock()
		slices.Sort(allowedOrdinals)
	}

	podsPerKey := make(map[BlockHash][]PodEntry)
	highestHitIdx := 0

	for idx, requestKey := range requestKeys {
		if idx&cancellationCheckMask == 0 && ctx.Err() != nil {
			return nil, ctx.Err()
		}
		pods, found := m.data.Get(requestKey)
		if !found {
			if traceLogger.Enabled() {
				traceLogger.Info("no pods found for key, cutting search", "key", requestKey)
			}
			break // early stop since prefix-chain breaks here
		}
		var filtered []PodEntry
		if pods != nil {
			filtered, _ = m.filteredEntries(pods, allowedOrdinals, hasFilter)
		}
		if len(filtered) == 0 {
			if traceLogger.Enabled() {
				traceLogger.Info("no pods found for key, cutting search", "key", requestKey)
			}
			break // early stop since prefix-chain breaks here
		}

		highestHitIdx = idx
		podsPerKey[requestKey] = filtered
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	if traceLogger.Enabled() {
		traceLogger.Info("lookup completed", "highest-hit-index", highestHitIdx,
			"pods-per-key", podsPerKeyPrintHelper(podsPerKey))
	}

	return podsPerKey, nil
}

// Add adds a set of engineKeys/requestKeys and their associated pod entries to the index backend.
// If engineKeys is nil, only requestKey -> PodEntry mappings are created (no engineKey -> requestKey mapping).
// This is used for speculative entries where engine keys are not yet known.
// When engineKeys is non-nil, the mapping type is inferred from the ratio of array lengths.
func (m *InMemoryIndex) Add(ctx context.Context, engineKeys, requestKeys []BlockHash, entries []PodEntry, geometry ...EngineGeometry) error {
	if len(requestKeys) == 0 || len(entries) == 0 {
		return fmt.Errorf("no keys or entries provided for adding to index")
	}

	traceLogger := log.FromContext(ctx).V(logging.TRACE).WithName("kvblock.InMemoryIndex.Add")

	// Intern once per call, before anything is written: a rejected batch
	// leaves no mapping and no ordinal behind. The same records apply to
	// every request key.
	records, err := m.internRecords(entries)
	if err != nil {
		return err
	}

	// Hold m.mu across the engine->request mappings and the pod entry inserts,
	// also when engineKeys is nil. Evict and Clear re-check emptiness under m.mu
	// before removing a request key or an engine key mapping, so they cannot
	// remove one that this call has written but whose entries it has not
	// inserted yet.
	m.mu.Lock()
	defer m.mu.Unlock()

	// Build engine->request mappings when engine keys are provided.
	// The ratio of array lengths determines the mapping type:
	//   equal  (4 eng, 4 req) -> 1:1   E0->R0, E1->R1, ...
	//   many:1 (4 eng, 1 req) -> E0->R0, E1->R0, E2->R0, E3->R0
	//   1:many (1 eng, 4 req) -> E0->[R0, R1, R2, R3]
	var mappingsBuf [walkBatchMax]*engineMapping
	mappings := mappingsBuf[:0]
	if engineKeys != nil {
		mappings = m.setEngineMappings(mappings, engineKeys, requestKeys, geometry...)
	}

	// Store requestKey -> PodCache mappings for all request keys, last key
	// first. Lookup matches a chain from its first key and stops at the first
	// miss, and the eviction hand moves from the oldest key toward the newest,
	// so the first key is inserted last for the hand to reach it last.
	// keep holds eviction off the keys this call inserts, so the chain it
	// writes is not cut before it is complete. The keys already present are
	// peeked and marked first, as the reads of a first-to-last insert marked
	// them, so inserting a missing tail key does not evict a resident prefix
	// key that the loop would then re-add without its other pods. A peeked
	// cache is used as is until an insert evicts; after that each key is
	// looked up again, since the eviction may have dropped it.
	var buf [walkBatchMax]peeked
	hits := m.data.PeekInto(requestKeys, buf[:])
	for _, h := range hits {
		h.node.markVisited()
	}
	keep := m.data.Batch()
	anyEvicted := false
	for i := len(requestKeys) - 1; i >= 0; i-- {
		requestKey := requestKeys[i]
		var podCache *PodCache
		var found bool
		if hits[i].pc != nil {
			if anyEvicted {
				podCache, found = m.data.Get(requestKey)
			} else {
				podCache, found = hits[i].pc, true
			}
		}
		if !found {
			newPodCache := &PodCache{}

			// Try to add, but use existing if another thread added it first
			// This is a bounded retry (1) - not perfectly safe but for practical use-cases and scenarios
			// this should be sufficient
			contains, evicted := m.data.ContainsOrAdd(requestKey, newPodCache, keep)
			anyEvicted = anyEvicted || evicted
			if contains {
				podCache, found = m.data.Get(requestKey)
				if !found { // Extremely irregular workload pattern - key evicted
					m.data.Add(requestKey, newPodCache, keep)
					podCache = newPodCache
				}
			} else {
				// We successfully added our cache
				podCache = newPodCache
			}
		}

		var mapping *engineMapping
		if len(mappings) > 0 {
			mapping = mappings[i]
		}
		delta, truncated, slots := podCache.addAll(records, m.podCacheSize, mapping, m.engineMappings)
		m.entries.Add(int64(delta))
		m.entrySlots.Add(int64(slots))
		if truncated > 0 {
			m.truncated.Add(int64(truncated))
			metrics.IndexTruncatedEntries.Add(float64(truncated))
		}

		if traceLogger.Enabled() {
			traceLogger.Info("added pods to key", "requestKey", requestKey, "pods", entries)
		}
	}

	m.engineMappings.settle()
	m.reportResidency()
	return nil
}

// setEngineMappings stores the proportional engine-key mappings without
// building the intermediate map. Distribution position i maps to engine key
// i*len(engineKeys)/n and request key i*len(requestKeys)/n, both monotone in
// i, so each engine key's request keys are one contiguous subslice of
// requestKeys: a run longer than one position arises only when
// len(requestKeys) equals n, where the subslice is exact, and every shorter
// run takes one request key. The mappings own their storage: both key slices are
// cloned once per call, so a caller reusing its buffers cannot rewrite a
// stored mapping, and the clones replace the per-mapping slices the
// map-based build allocated. Each run is capped at its length, so an append
// to a run returned to a caller allocates instead of writing the next engine
// key's run. Engine keys within one Add are distinct (per-event block hashes are
// chained), except for a key that is repeated for each of its request keys: its
// neighbors form one run. The caller holds mu.
//
// It returns the mapping of each request key, in out's storage when that is large
// enough, or nil for a request key that no engine key maps to.
func (m *InMemoryIndex) setEngineMappings(out []*engineMapping, engineKeys, requestKeys []BlockHash, geometry ...EngineGeometry) []*engineMapping {
	e, r := len(engineKeys), len(requestKeys)
	if e == 0 || r == 0 {
		return nil
	}
	out = slices.Grow(out[:0], r)[:r]
	clear(out)
	engineKeys, requestKeys = slices.Clone(engineKeys), slices.Clone(requestKeys)
	n := max(e, r)
	var sizes EngineGeometry
	if len(geometry) > 0 {
		sizes = geometry[0]
	}
	m.engineMappings.mu.Lock()
	defer m.engineMappings.mu.Unlock()
	// Runs are stored last to first, so a repeated engine key keeps its first one.
	for next := n; next > 0; {
		pe := (next - 1) * e / n
		prev := next - 1
		for prev > 0 && ((prev-1)*e/n == pe || r == n && engineKeys[(prev-1)*e/n] == engineKeys[pe]) {
			prev--
		}
		lo := prev * r / n
		hi := lo + next - prev
		interior := false
		if e > r {
			// A many:1 engine block names a request key only when it ends
			// one, mirroring engineToRequestMapping's geometry pass.
			interior = !endsCanonicalBlock(pe, e, r, sizes)
			if !interior && sizes.valid() {
				lo = min((pe+1)*sizes.BlockSize/sizes.CanonicalBlockSize-1, r-1)
				hi = lo + 1
			}
		}
		mapping := m.engineMappings.storeLocked(engineKeys[pe:pe+1:pe+1], requestKeys[lo:hi:hi], interior, out[lo])
		for i := lo; i < hi; i++ {
			out[i] = mapping
		}
		next = prev
	}
	return out
}

// Evict removes keys and their associated pod entries from the index backend.
// keyType indicates whether the keys are EngineKeys (each resolved independently
// via the engine→request mapping) or RequestKeys (used directly).
// A non-nil error means the index is unchanged.
func (m *InMemoryIndex) Evict(ctx context.Context, keyType KeyType, keys []BlockHash, entries []PodEntry) error {
	if len(keys) == 0 || len(entries) == 0 {
		return fmt.Errorf("no keys or entries provided for eviction from index")
	}

	traceLogger := log.FromContext(ctx).V(logging.TRACE).WithName("kvblock.InMemoryIndex.Evict")

	records := m.lookupRecords(entries)

	switch keyType {
	case EngineKey:
		// Resolve each engine key's request keys and evict the pod entries.
		// Do not hold mu here: evictPodsFromRequestKey takes it to remove an
		// emptied request key.
		var released []*engineMapping
		for _, key := range keys {
			mapping := m.engineMappings.resolve(key).mapping
			if mapping == nil {
				if traceLogger.Enabled() {
					traceLogger.Info("engineKey not found in mapping, nothing to evict", "engineKey", key)
				}
				continue
			}
			for _, rk := range mapping.requestKeys {
				m.evictPodsFromRequestKey(rk, key, records, entries, &released, traceLogger)
			}
		}

		// One lock hold covers every engine key's residency check and mapping
		// removal, keeping the Add-vs-Evict TOCTOU protection while batching.
		m.mu.Lock()
		for _, mapping := range released {
			m.engineMappings.release(mapping)
		}
		for _, key := range keys {
			mapping := m.engineMappings.resolve(key).mapping
			if mapping != nil && mapping.entries == 0 && !m.anyResidentLocked(mapping.requestKeys) {
				m.engineMappings.delete(key)
			}
		}
		m.engineMappings.settle()
		m.mu.Unlock()
		m.reportResidency()
		return nil
	case RequestKey:
		var released []*engineMapping
		for _, key := range keys {
			m.evictPodsFromRequestKey(key, EmptyBlockHash, records, entries, &released, traceLogger)
		}
		m.releaseMappings(released)
		m.reportResidency()
		return nil
	default:
		return fmt.Errorf("unknown key type: %d", keyType)
	}
}

// evictPodsFromRequestKey removes the given pod records from a single request key's cache.
// If the cache becomes empty, the request key is removed from the index. The
// mappings of the removed records are appended to released.
func (m *InMemoryIndex) evictPodsFromRequestKey(requestKey, engineKey BlockHash, records []EntryRef, entries []PodEntry, released *[]*engineMapping, traceLogger logr.Logger) {
	podCache, found := m.data.Peek(requestKey)
	if !found || podCache == nil {
		if traceLogger.Enabled() {
			traceLogger.Info("requestKey not found in index, nothing to evict", "requestKey", requestKey, "engineKey", engineKey)
		}
		return
	}

	removedEntries, slots, isEmpty := podCache.removeAll(records, released)
	m.entries.Add(-int64(removedEntries))
	m.entrySlots.Add(int64(slots))

	if traceLogger.Enabled() {
		traceLogger.Info("evicted pods from key", "requestKey", requestKey, "engineKey", engineKey, "pods", entries)
	}

	if !isEmpty {
		return
	}

	m.mu.Lock()
	removed := m.removeIfEmptyLocked(requestKey, evictionsEmpty)
	m.mu.Unlock()
	if removed && traceLogger.Enabled() {
		traceLogger.Info("removed requestKey from index as no pods remain", "requestKey", requestKey)
	}
}

// anyResidentLocked reports whether one of the request keys has a pod entry. The
// caller holds mu.
func (m *InMemoryIndex) anyResidentLocked(requestKeys []BlockHash) bool {
	return slices.ContainsFunc(requestKeys, func(requestKey BlockHash) bool {
		podCache, found := m.data.Peek(requestKey)
		return found && podCache != nil && podCache.size() > 0
	})
}

// releaseMappings releases the mappings of removed entries.
func (m *InMemoryIndex) releaseMappings(released []*engineMapping) {
	if len(released) == 0 {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	for _, mapping := range released {
		m.engineMappings.release(mapping)
	}
	m.engineMappings.settle()
}

// removeIfEmptyLocked removes requestKey from the index if its cache holds no
// entries, and reports whether it did, counting the removal on cause. The
// caller holds m.mu, so an Add that already fetched this cache has finished
// its write before the check.
func (m *InMemoryIndex) removeIfEmptyLocked(requestKey BlockHash, cause prometheus.Counter) bool {
	podCache, found := m.data.Peek(requestKey)
	if !found || podCache == nil {
		return false
	}

	if podCache.size() > 0 {
		return false
	}
	// The cache cannot gain entries before the removal: Add holds m.mu across
	// its inserts, and the caller holds m.mu here.
	m.data.Remove(requestKey)
	cause.Inc()
	return true
}

// Clear removes the pod's entries on deviceTiers, or on every device tier when
// none is given.
// O(N) over the index for a pod it has held, and O(1) for a pod it never held,
// such as one whose first snapshot is about to load. It removes the request keys
// it empties under one m.mu hold per chunk of keys, re-checking each key's
// emptiness under the lock, and releases their engine mappings in chunks too.
// Lookup does not take m.mu, so Clear does not stall Lookup.
//
// Context cancellation does not interrupt Clear.
//
// Clear does not delete an engine mapping. One without pod entries is idle: the pod
// can store the same blocks again, and until then the mapping resolves to an emptied
// request key, which breaks the prefix chain in Lookup.
func (m *InMemoryIndex) Clear(ctx context.Context, podIdentifier string, deviceTiers ...string) error {
	traceLogger := log.FromContext(ctx).V(logging.TRACE).WithName("kvblock.InMemoryIndex.Clear")

	start := time.Now()

	// A pod is interned by its first Add and never released.
	podOrdinal, interned := m.pods.lookup(podIdentifier)
	if !interned {
		return nil
	}

	// One m.mu hold per chunk bounds how long Clear blocks Add.
	const clearChunkSize = 1024
	var emptied []BlockHash
	var released []*engineMapping
	for _, requestKey := range m.data.Keys() {
		// Peek so a clear does not mark the keys it scans visited.
		podCache, found := m.data.Peek(requestKey)
		if !found || podCache == nil {
			continue
		}

		matched := slices.DeleteFunc(podCache.matching(podOrdinal), func(ref EntryRef) bool {
			entry := PodEntry{PodIdentifier: podIdentifier, DeviceTier: m.tiers.name(ref.TierOrdinal), EntryAttrs: ref.EntryAttrs}
			return !entry.onTiers(deviceTiers)
		})
		if len(matched) == 0 {
			continue
		}
		removed, slots, empty := podCache.removeAll(matched, &released)
		m.entries.Add(-int64(removed))
		m.entrySlots.Add(int64(slots))
		if empty {
			emptied = append(emptied, requestKey)
		}
		if len(released) >= clearChunkSize {
			m.releaseMappings(released)
			released = released[:0]
		}
	}
	m.releaseMappings(released)

	for chunk := range slices.Chunk(emptied, clearChunkSize) {
		m.mu.Lock()
		for _, requestKey := range chunk {
			m.removeIfEmptyLocked(requestKey, evictionsClear)
		}
		m.mu.Unlock()
	}

	metrics.IndexClearDuration.Observe(time.Since(start).Seconds())
	m.reportResidency()
	traceLogger.Info("cleared pod from index", "pod", podIdentifier, "deviceTiers", deviceTiers)
	return nil
}

// GetRequestKey returns the last request key (highest index in the chain) associated with the given engineKey.
// This is what Pool uses for parent hash resolution.
// Returns an error if the engineKey mapping is missing (e.g., already evicted).
func (m *InMemoryIndex) GetRequestKey(ctx context.Context, engineKey BlockHash) (BlockHash, error) {
	ref := m.engineMappings.resolve(engineKey)
	if ref.mapping == nil {
		return EmptyBlockHash, fmt.Errorf("%w: engine key not found: %s", ErrNoRequestKey, engineKey.String())
	}
	if ref.interior {
		return EmptyBlockHash, fmt.Errorf("%w: engine key %s ends inside a canonical block", ErrNoRequestKey, engineKey.String())
	}
	return ref.mapping.requestKeys[len(ref.mapping.requestKeys)-1], nil
}

// GetRequestKeys resolves each engine key on its own and does not take mu, so
// a result can hold mappings from before and after a concurrent Add.
func (m *InMemoryIndex) GetRequestKeys(ctx context.Context, engineKeys []BlockHash) ([][]BlockHash, error) {
	if len(engineKeys) == 0 {
		return nil, nil
	}
	groups := make([][]BlockHash, len(engineKeys))
	for i, engineKey := range engineKeys {
		if mapping := m.engineMappings.resolve(engineKey).mapping; mapping != nil {
			groups[i] = mapping.requestKeys
		}
	}
	return groups, nil
}

// podsPerKeyPrintHelper formats a map of keys to pod names for printing.
func podsPerKeyPrintHelper(ks map[BlockHash][]PodEntry) string {
	var b strings.Builder
	for k, v := range ks {
		fmt.Fprintf(&b, "%s: %v\n", k.String(), collections.SliceMap(v, func(pod PodEntry) string {
			return pod.String()
		}))
	}
	return b.String()
}
