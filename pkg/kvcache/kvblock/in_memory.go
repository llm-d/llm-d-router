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
		sets:           newEntrySets(),
		mixed:          make(map[uint32][]uint32),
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
	// mu serializes writers: Add and Evict hold it for the whole call, and Clear for a
	// chunk of keys. Readers do not take it.
	mu sync.Mutex
	// data holds the pod entries of each request key.
	data *lruStore
	// sets holds the sets of pod entries that the request keys share.
	sets *entrySets
	// mixed holds the mapping of each pod entry, in the order of the entries, for the
	// slots in data whose mapping is mixedMappings.
	mixed map[uint32][]uint32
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
	// truncated is the cumulative count of per-key pod-cap drops.
	truncated atomic.Int64
	// change and mappingsBuf are the working memory of a write: what it makes of the
	// last key's entries, and where it assembles the mappings of a key's entries.
	change      change
	mappingsBuf []uint32
	// gaugesLeft is set by LeaveResidencyGauges.
	gaugesLeft bool
}

// mixedMappings is the mapping of a request key whose pod entries are not all stored
// under one engine mapping, as when engines hash the same tokens differently.
const mixedMappings = ^uint32(0)

// onKeyEvicted takes the entries of a key that the store evicts for capacity. An Add
// caused it, which holds mu and settles the mappings before it is done.
func (m *InMemoryIndex) onKeyEvicted(slot uint32, n *sieveNode) {
	set := n.set.Load()
	if set == nil {
		return
	}
	evictionsCapacity.Inc()
	if n.mapping == mixedMappings {
		for _, mapping := range m.mixed[slot] {
			m.engineMappings.release(mapping, 1)
		}
	} else {
		m.engineMappings.release(n.mapping, len(set.entries))
	}
	m.setEntries(slot, n, nil)
}

var _ Index = &InMemoryIndex{}

// setEntries makes set the entries of the key in slot. A key without entries has no
// mapping.
func (m *InMemoryIndex) setEntries(slot uint32, n *sieveNode, set *entrySet) {
	old := n.set.Load()
	if old != set {
		m.sets.hold(set)
		n.set.Store(set)
		m.sets.release(old)
	}
	if set == nil {
		m.setMapping(slot, n, 0)
	}
}

// setMapping makes mapping the engine mapping of every entry of the key in slot.
func (m *InMemoryIndex) setMapping(slot uint32, n *sieveNode, mapping uint32) {
	if n.mapping == mixedMappings {
		delete(m.mixed, slot)
	}
	n.mapping = mapping
}

// setMappings makes mappings, in the order of the entries, the engine mappings of the
// key in slot. It does not keep the slice.
func (m *InMemoryIndex) setMappings(slot uint32, n *sieveNode, mappings []uint32) {
	for _, mapping := range mappings {
		if mapping != mappings[0] {
			m.mixed[slot] = append(m.mixed[slot][:0], mappings...)
			n.mapping = mixedMappings
			return
		}
	}
	m.setMapping(slot, n, mappings[0])
}

// mappingsOf returns the engine mapping of each of the key's count entries in
// mappingsBuf.
func (m *InMemoryIndex) mappingsOf(slot uint32, n *sieveNode, count int) []uint32 {
	mappings := m.mappingsBuf[:0]
	if n.mapping == mixedMappings {
		mappings = append(mappings, m.mixed[slot]...)
	} else {
		for range count {
			mappings = append(mappings, n.mapping)
		}
	}
	m.mappingsBuf = mappings
	return mappings
}

// change is what a write makes of a set of entries. The keys of one write mostly have
// the same entries, so the write keeps the change of the last key for the next one.
type change struct {
	from, to *entrySet
	// moves are the entries that leave their position, in the order they do.
	moves []move
	// truncated is the number of entries that the capacity bound dropped.
	truncated int
	known     bool
}

// newChange returns the index's change for a write that starts. The caller holds mu.
func (m *InMemoryIndex) newChange() *change {
	m.change.known = false
	return &m.change
}

// covers reports whether c is the change of a key with the entries of from.
func (c *change) covers(from *entrySet) bool {
	// Without a key that holds it, to is no longer the set of its entries.
	return c.known && c.from == from && (c.to == nil || c.to.keys > 0)
}

// move is an entry that leaves the list at index, or with an index of the list's
// length, none. An Add then appends the record it is about.
type move struct {
	index int
	// refresh is set when the record appended is the entry that left.
	refresh bool
}

// add works out into c what records make of the entries of from: an existing entry
// refreshes its recency, a new entry appends, and overflow evicts the entry
// overflowVictim selects. capacity bounds the entry count; a non-positive capacity
// leaves it unbounded.
func (c *change) add(sets *entrySets, from *entrySet, records []EntryRef, capacity int) {
	*c = change{from: from, moves: c.moves[:0], known: true}
	entries := sets.scratch[:0]
	entries = append(entries, from.list()...)
	for i := range records {
		rec := &records[i]
		at := slices.IndexFunc(entries, func(e EntryRef) bool { return e.same(rec) })
		refresh := at >= 0
		if !refresh {
			at = len(entries)
			if capacity > 0 && len(entries) >= capacity {
				if at = overflowVictim(entries, rec.Speculative); at < 0 {
					continue
				}
				c.truncated++
			}
		}
		c.moves = append(c.moves, move{index: at, refresh: refresh})
		if at < len(entries) {
			entries = slices.Delete(entries, at, at+1)
		}
		entries = append(entries, *rec)
	}
	sets.scratch = entries
	c.to = sets.of(entries)
}

// remove works out into c what is left of the entries of from without those that
// gone selects.
func (c *change) remove(sets *entrySets, from *entrySet, gone func(*EntryRef) bool) {
	*c = change{from: from, moves: c.moves[:0], known: true}
	kept := sets.scratch[:0]
	for i := range from.list() {
		if e := &from.entries[i]; gone(e) {
			c.moves = append(c.moves, move{index: i})
		} else {
			kept = append(kept, *e)
		}
	}
	sets.scratch = kept
	if c.to = from; len(c.moves) > 0 {
		c.to = sets.of(kept)
	}
}

// addEntries applies c, from change.add, to the key in slot. The entries are stored
// under mapping. When it is zero, an existing entry keeps the one it has.
func (m *InMemoryIndex) addEntries(slot uint32, n *sieveNode, c *change, mapping uint32) {
	table := m.engineMappings
	count := len(c.from.list())
	if n.mapping == mapping || count == 0 {
		// The entries are under one mapping before and after.
		table.hold(mapping, len(c.to.list())-count)
		m.setEntries(slot, n, c.to)
		n.mapping = mapping
		return
	}
	mappings := m.mappingsOf(slot, n, count)
	for _, mv := range c.moves {
		old, now := uint32(0), mapping
		if mv.index < len(mappings) {
			old = mappings[mv.index]
			mappings = slices.Delete(mappings, mv.index, mv.index+1)
		}
		if mapping == 0 && mv.refresh {
			now = old
		}
		if old != now {
			table.hold(now, 1)
			table.release(old, 1)
		}
		mappings = append(mappings, now)
	}
	m.mappingsBuf = mappings
	m.setEntries(slot, n, c.to)
	m.setMappings(slot, n, mappings)
}

// removeEntries applies c, from change.remove, to the key in slot, and reports
// whether the key has entries left. When it has none, the key leaves the index and
// counts on cause. The caller settles the mappings.
func (m *InMemoryIndex) removeEntries(slot uint32, n *sieveNode, c *change, cause prometheus.Counter) bool {
	if n.mapping != mixedMappings {
		m.engineMappings.release(n.mapping, len(c.moves))
	} else if len(c.moves) > 0 {
		mappings := m.mappingsOf(slot, n, 0)
		kept, next := mappings[:0], 0
		for i, mapping := range mappings {
			if next < len(c.moves) && c.moves[next].index == i {
				m.engineMappings.release(mapping, 1)
				next++
			} else {
				kept = append(kept, mapping)
			}
		}
		if len(kept) > 0 {
			m.setMappings(slot, n, kept)
		}
	}
	m.setEntries(slot, n, c.to)
	if c.to != nil {
		return true
	}
	m.data.Remove(slot)
	cause.Inc()
	return false
}

// overflowVictim returns the position of the entry a new record replaces in a
// full list, or -1 when the record is dropped. The least recent speculative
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

// filteredEntries returns the entries whose PodIdentifier is in allowed, or all
// entries when allowed is empty.
func filteredEntries(entries []EntryRef, allowed sets.Set[string]) (filtered []PodEntry) {
	if allowed.Len() == 0 {
		filtered = make([]PodEntry, 0, len(entries))
	}
	for i := range entries {
		if allowed.Len() == 0 || allowed.Has(entries[i].PodIdentifier) {
			filtered = append(filtered, entries[i].PodEntry)
		}
	}
	return filtered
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
			PodEntry:    entry,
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

	podsPerKey := make(map[BlockHash][]PodEntry)
	highestHitIdx := 0

	for idx, requestKey := range requestKeys {
		if idx&cancellationCheckMask == 0 && ctx.Err() != nil {
			return nil, ctx.Err()
		}
		node, found := m.data.Get(requestKey)
		if !found {
			if traceLogger.Enabled() {
				traceLogger.Info("no pods found for key, cutting search", "key", requestKey)
			}
			break // early stop since prefix-chain breaks here
		}
		filtered := filteredEntries(node.entries(), podIdentifierSet)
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

	m.mu.Lock()
	defer m.mu.Unlock()

	// Build engine->request mappings when engine keys are provided.
	// The ratio of array lengths determines the mapping type:
	//   equal  (4 eng, 4 req) -> 1:1   E0->R0, E1->R1, ...
	//   many:1 (4 eng, 1 req) -> E0->R0, E1->R0, E2->R0, E3->R0
	//   1:many (1 eng, 4 req) -> E0->[R0, R1, R2, R3]
	var mappingsBuf [walkBatchMax]uint32
	mappings := mappingsBuf[:0]
	if engineKeys != nil {
		mappings = m.setEngineMappings(mappings, engineKeys, requestKeys, geometry...)
	}

	// Store the pod entries of all request keys, last key
	// first. Lookup matches a chain from its first key and stops at the first
	// miss, and the eviction hand moves from the oldest key toward the newest,
	// so the first key is inserted last for the hand to reach it last.
	// keep holds eviction off the keys this call inserts, so the chain it
	// writes is not cut before it is complete. The keys already present are
	// marked first, as the reads of a first-to-last insert marked
	// them, so inserting a missing tail key does not evict a resident prefix
	// key that the loop would then re-add without its other pods. A slot found
	// is used as is until an insert evicts; after that each key is
	// looked up again, since the eviction may have dropped it.
	var buf [walkBatchMax]uint32
	slots := buf[:0]
	for _, requestKey := range requestKeys {
		slot := m.data.find(requestKey)
		if slot != 0 {
			m.data.mark(slot)
		}
		slots = append(slots, slot)
	}
	keep := m.data.Batch()
	anyEvicted := false
	c := m.newChange()
	for i := len(requestKeys) - 1; i >= 0; i-- {
		requestKey := requestKeys[i]
		slot := slots[i]
		if slot == 0 || anyEvicted {
			// The key can also be one that this call has inserted, when it is
			// listed twice.
			if slot = m.data.find(requestKey); slot != 0 {
				m.data.mark(slot)
			} else {
				var evicted bool
				slot, evicted = m.data.Insert(requestKey, keep)
				anyEvicted = anyEvicted || evicted
			}
		}

		var mapping uint32
		if len(mappings) > 0 {
			mapping = mappings[i]
		}
		n := m.data.nodes.at(slot)
		if from := n.set.Load(); !c.covers(from) {
			c.add(m.sets, from, records, m.podCacheSize)
		}
		m.addEntries(slot, n, c, mapping)
		if c.truncated > 0 {
			m.truncated.Add(int64(c.truncated))
			metrics.IndexTruncatedEntries.Add(float64(c.truncated))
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
// run takes one request key. The mappings own their storage: request keys that a
// mapping keeps as a run are cloned once per call, so a caller reusing its buffers
// cannot rewrite a stored mapping. Each run is capped at its length, so an append
// to a run returned to a caller allocates instead of writing the next engine
// key's run. Engine keys within one Add are distinct (per-event block hashes are
// chained), except for a key that is repeated for each of its request keys: its
// neighbors form one run. The caller holds mu.
//
// It returns the mapping of each request key, in out's storage when that is large
// enough, or zero for a request key that no engine key maps to.
func (m *InMemoryIndex) setEngineMappings(out []uint32, engineKeys, requestKeys []BlockHash, geometry ...EngineGeometry) []uint32 {
	e, r := len(engineKeys), len(requestKeys)
	if e == 0 || r == 0 {
		return nil
	}
	out = slices.Grow(out[:0], r)[:r]
	clear(out)
	cloned := false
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
		if hi > lo+1 && !cloned {
			requestKeys, cloned = slices.Clone(requestKeys), true
		}
		mapping := m.engineMappings.storeLocked(engineKeys[pe], requestKeys[lo:hi:hi], interior, out[lo])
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

	if keyType != EngineKey && keyType != RequestKey {
		return fmt.Errorf("unknown key type: %d", keyType)
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	c := m.newChange()
	if keyType == RequestKey {
		for _, key := range keys {
			m.evictFromKey(key, EmptyBlockHash, entries, c, traceLogger)
		}
	} else {
		for _, key := range keys {
			mapping := m.engineMappings.resolveLocked(key)
			if mapping == 0 {
				if traceLogger.Enabled() {
					traceLogger.Info("engineKey not found in mapping, nothing to evict", "engineKey", key)
				}
				continue
			}
			for _, requestKey := range m.engineMappings.requestKeysLocked(mapping) {
				m.evictFromKey(requestKey, key, entries, c, traceLogger)
			}
		}
		for _, key := range keys {
			mapping := m.engineMappings.resolveLocked(key)
			if mapping != 0 && !m.engineMappings.held(mapping) && !m.anyResident(m.engineMappings.requestKeysLocked(mapping)) {
				m.engineMappings.delete(key)
			}
		}
	}
	m.engineMappings.settle()
	m.reportResidency()
	return nil
}

// evictFromKey removes the given pod entries from a request key, and the key from the
// index when that leaves it without entries. c carries the change from one key of the
// call to the next.
func (m *InMemoryIndex) evictFromKey(requestKey, engineKey BlockHash, entries []PodEntry, c *change, traceLogger logr.Logger) {
	slot := m.data.find(requestKey)
	if slot == 0 {
		if traceLogger.Enabled() {
			traceLogger.Info("requestKey not found in index, nothing to evict", "requestKey", requestKey, "engineKey", engineKey)
		}
		return
	}

	n := m.data.nodes.at(slot)
	if from := n.set.Load(); !c.covers(from) {
		c.remove(m.sets, from, func(e *EntryRef) bool { return slices.Contains(entries, e.PodEntry) })
	}
	left := m.removeEntries(slot, n, c, evictionsEmpty)
	if traceLogger.Enabled() {
		traceLogger.Info("evicted pods from key", "requestKey", requestKey, "engineKey", engineKey, "pods", entries)
		if !left {
			traceLogger.Info("removed requestKey from index as no pods remain", "requestKey", requestKey)
		}
	}
}

// anyResident reports whether one of the request keys has a pod entry. The
// caller holds mu.
func (m *InMemoryIndex) anyResident(requestKeys []BlockHash) bool {
	return slices.ContainsFunc(requestKeys, func(requestKey BlockHash) bool {
		return m.data.find(requestKey) != 0
	})
}

// Clear removes the pod's entries on deviceTiers, or on every device tier when
// none is given.
// O(N) over the index for a pod it has held, and O(1) for a pod it never held,
// such as one whose first snapshot is about to load. It finds the pod's keys first,
// and then removes the entries and the request keys that this empties under one m.mu
// hold per chunk of keys.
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
	m.pods.mu.Lock()
	pod, interned := m.pods.ids[podIdentifier]
	m.pods.mu.Unlock()
	if !interned {
		return nil
	}
	cleared := func(e *EntryRef) bool { return e.PodOrdinal == pod && e.onTiers(deviceTiers) }

	// One m.mu hold per chunk bounds how long Clear blocks Add.
	const clearChunkSize = 1024
	for chunk := range slices.Chunk(m.data.holding(cleared), clearChunkSize) {
		m.mu.Lock()
		c := m.newChange()
		for _, key := range chunk {
			n := m.data.nodes.at(key.slot)
			from := n.set.Load()
			if n.seq() != key.seq || from == nil {
				continue // the key left the index
			}
			if !c.covers(from) {
				c.remove(m.sets, from, cleared)
			}
			m.removeEntries(key.slot, n, c, evictionsClear)
		}
		m.engineMappings.settle()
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
	requestKey, interior, found := m.engineMappings.lastRequestKey(engineKey)
	if !found {
		return EmptyBlockHash, fmt.Errorf("%w: engine key not found: %s", ErrNoRequestKey, engineKey.String())
	}
	if interior {
		return EmptyBlockHash, fmt.Errorf("%w: engine key %s ends inside a canonical block", ErrNoRequestKey, engineKey.String())
	}
	return requestKey, nil
}

// GetRequestKeys resolves the engine keys together and does not take mu.
func (m *InMemoryIndex) GetRequestKeys(ctx context.Context, engineKeys []BlockHash) ([][]BlockHash, error) {
	if len(engineKeys) == 0 {
		return nil, nil
	}
	return m.engineMappings.requestKeys(engineKeys), nil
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
