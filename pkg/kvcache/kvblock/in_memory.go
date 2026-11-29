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
	lru "github.com/hashicorp/golang-lru/v2"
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
	// it against available memory.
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

	index := &InMemoryIndex{
		podCacheSize: podCacheSize,
		pods:         newInterner(maxInternedPods), tiers: newInterner(maxInternedTiers),
		owners:        make(map[BlockHash]map[PodEntry]sets.Set[BlockHash]),
		engineEntries: make(map[BlockHash]map[BlockHash]sets.Set[PodEntry]),
		constituents:  make(map[BlockHash]sets.Set[BlockHash]),
	}
	cache, err := newLRUStore(cfg.Size, index.onKeyEvicted)
	if err != nil {
		return nil, fmt.Errorf("failed to initialize in-memory index: %w", err)
	}
	index.data = cache
	engineToRequestKeys, err := lru.NewWithEvict[BlockHash, []BlockHash](cfg.Size,
		func(engineKey BlockHash, _ []BlockHash) { index.releaseEngine(engineKey) })
	if err != nil {
		return nil, fmt.Errorf("failed to initialize in-memory engine key map: %w", err)
	}
	index.engineToRequestKeys = engineToRequestKeys
	return index, nil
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
	// mu protects engine-key-level check-and-act operations (Evict's allEmpty
	// check + mapping removal vs Add's pod entry insertion) to prevent TOCTOU races.
	mu sync.RWMutex
	// owners and engineEntries track distinct engine references to resident entries.
	owners        map[BlockHash]map[PodEntry]sets.Set[BlockHash]
	engineEntries map[BlockHash]map[BlockHash]sets.Set[PodEntry]
	// constituents groups smaller engine blocks that jointly back one canonical key.
	constituents map[BlockHash]sets.Set[BlockHash]
	// data holds the mapping of requestKeys to sets of pod identifiers.
	data *lruStore
	// engineToRequestKeys holds the mapping of engineKeys to requestKeys.
	engineToRequestKeys *lru.Cache[BlockHash, []BlockHash]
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
	// the sum of the PodCache entry-slice capacities (the slices double on
	// growth and never shrink, so slots track allocated heap), and truncated
	// the cumulative per-key pod-cap drops. All three feed the residency
	// gauges and Stats.
	entries    atomic.Int64
	entrySlots atomic.Int64
	truncated  atomic.Int64
}

// onKeyEvicted accounts a main-store LRU eviction. Remove fires the same
// callback for keys the backend removes deliberately, but those are emptied
// first, so a non-empty cache here is a capacity eviction. The cache is
// drained under its own lock, so an Evict or Clear that peeked it
// concurrently cannot subtract the same entries here and in removeAll.
func (m *InMemoryIndex) onKeyEvicted(key BlockHash, pc *PodCache) {
	m.forgetRequestOwners(key)
	if pc == nil {
		return
	}
	entries, slots := pc.drain()
	if entries > 0 {
		m.entries.Add(-int64(entries))
		evictionsCapacity.Inc()
	}
	if slots > 0 {
		m.entrySlots.Add(-int64(slots))
	}
}

var _ Index = &InMemoryIndex{}

// PodCache holds one request key's pod entries in LRU order (least recent
// first), bounded by the index's podCacheSize. At per-key pod counts the
// linear slice operations are cheaper than a map-backed LRU, and iteration
// allocates nothing.
type PodCache struct {
	// mu protects entries.
	mu sync.Mutex
	// entries is ordered least recently added first.
	entries []EntryRef
	// capacity bounds len(entries); see overflowVictim for the entry an
	// add beyond it evicts.
	capacity int
}

// addAll inserts records with LRU semantics: an existing entry refreshes its
// recency, a new entry appends, and overflow evicts the entry overflowVictim
// selects. It returns the entry-count change, the count of pods dropped by
// the capacity bound, and the growth of the entry-slice capacity.
func (pc *PodCache) addAll(recs []EntryRef) (delta, truncated, slots int) {
	pc.mu.Lock()
	defer pc.mu.Unlock()
	before := cap(pc.entries)
	for _, rec := range recs {
		found := false
		for i := range pc.entries {
			if pc.entries[i].PodEntry == rec.PodEntry {
				copy(pc.entries[i:], pc.entries[i+1:])
				pc.entries[len(pc.entries)-1] = rec
				found = true
				break
			}
		}
		if found {
			continue
		}
		if pc.capacity > 0 && len(pc.entries) >= pc.capacity {
			victim := pc.overflowVictim(rec.Speculative)
			if victim < 0 {
				continue
			}
			copy(pc.entries[victim:], pc.entries[victim+1:])
			pc.entries[len(pc.entries)-1] = rec
			truncated++
			continue
		}
		pc.entries = append(pc.entries, rec)
		delta++
	}
	return delta, truncated, cap(pc.entries) - before
}

// drain empties the cache and reports the entry and slot counts it held.
// Called only from the store's eviction callback, after the key left the
// store, to keep the entry counters exact across a concurrent removeAll.
func (pc *PodCache) drain() (entries, slots int) {
	pc.mu.Lock()
	defer pc.mu.Unlock()
	n, c := len(pc.entries), cap(pc.entries)
	pc.entries = nil
	return n, c
}

// overflowVictim returns the position of the entry a new record replaces in a
// full cache, or -1 when the record is dropped. The least recent speculative
// entry goes first. With none left, a confirmed record replaces the least
// recent entry and a speculative record is dropped: a speculative entry
// expires with its lease, while an engine announces a cached block once, so
// an evicted confirmed entry stays out of the index. pc.mu must be held.
func (pc *PodCache) overflowVictim(speculative bool) int {
	for i := range pc.entries {
		if pc.entries[i].Speculative {
			return i
		}
	}
	if speculative {
		return -1
	}
	return 0
}

// removeAll deletes the given entries and reports how many it removed and
// whether the cache is empty afterwards.
func (pc *PodCache) removeAll(entries []PodEntry) (removed int, empty bool) {
	pc.mu.Lock()
	defer pc.mu.Unlock()
	for _, entry := range entries {
		for i := range pc.entries {
			if pc.entries[i].PodEntry == entry {
				pc.entries = append(pc.entries[:i], pc.entries[i+1:]...)
				removed++
				break
			}
		}
	}
	return removed, len(pc.entries) == 0
}

// filteredEntries returns the entries whose PodIdentifier is in allowed (all
// entries when allowed is empty) plus the unfiltered entry count.
func (pc *PodCache) filteredEntries(allowed sets.Set[string]) (filtered []PodEntry, total int) {
	pc.mu.Lock()
	defer pc.mu.Unlock()
	total = len(pc.entries)
	if total == 0 {
		return nil, 0
	}
	if allowed.Len() == 0 {
		filtered = make([]PodEntry, 0, total)
		for i := range pc.entries {
			filtered = append(filtered, pc.entries[i].PodEntry)
		}
		return filtered, total
	}
	for i := range pc.entries {
		if allowed.Has(pc.entries[i].PodIdentifier) {
			filtered = append(filtered, pc.entries[i].PodEntry)
		}
	}
	return filtered, total
}

// matching returns the entries belonging to podIdentifier.
func (pc *PodCache) matching(podIdentifier string) []PodEntry {
	pc.mu.Lock()
	defer pc.mu.Unlock()
	var matched []PodEntry
	for i := range pc.entries {
		if pc.entries[i].PodIdentifier == podIdentifier {
			matched = append(matched, pc.entries[i].PodEntry)
		}
	}
	return matched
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
// and recency-promotion rules. It retains Lookup's empty-input error.
func (m *InMemoryIndex) Lookup(ctx context.Context, requestKeys []BlockHash,
	podIdentifierSet sets.Set[string],
) (map[BlockHash][]PodEntry, error) {
	if len(requestKeys) == 0 {
		return nil, fmt.Errorf("no requestKeys provided for lookup")
	}

	traceLogger := log.FromContext(ctx).V(logging.TRACE).WithName("kvblock.InMemoryIndex.Lookup")

	podsPerKey := make(map[BlockHash][]PodEntry)
	highestHitIdx := 0
	visited := 0
	// Every exit, cancellation included, refreshes what was read.
	defer func() { m.promoteReadKeys(requestKeys[:visited]) }()

	for idx, requestKey := range requestKeys {
		if idx&cancellationCheckMask == 0 && ctx.Err() != nil {
			return nil, ctx.Err()
		}
		pods, found := m.data.Peek(requestKey)
		if !found {
			if traceLogger.Enabled() {
				traceLogger.Info("no pods found for key, cutting search", "key", requestKey)
			}
			break // early stop since prefix-chain breaks here
		}
		var filtered []PodEntry
		if pods != nil {
			filtered, _ = pods.filteredEntries(podIdentifierSet)
		}
		visited = idx + 1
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

// Bound the temporary storage retained after unusually long reads.
const maxPooledPromotionKeys = 1024

type promotionBuffer struct {
	seen  map[BlockHash]struct{}
	order []BlockHash
}

var promotionBuffers = sync.Pool{
	New: func() any {
		return &promotionBuffer{seen: make(map[BlockHash]struct{})}
	},
}

func (b *promotionBuffer) reset() {
	clear(b.seen)
	b.order = b.order[:0]
}

func (b *promotionBuffer) reusable() bool {
	return cap(b.order) <= maxPooledPromotionKeys && len(b.seen) <= maxPooledPromotionKeys
}

// A read refreshes the mappings needed to keep its resident entries evictable.
func (m *InMemoryIndex) promoteReadKeys(keys []BlockHash) {
	if len(keys) == 0 {
		return
	}
	buf := promotionBuffers.Get().(*promotionBuffer)
	buf.reset()
	defer func() {
		if buf.reusable() {
			promotionBuffers.Put(buf)
		}
	}()
	m.mu.RLock()
	defer m.mu.RUnlock()
	m.data.Promote(keys)
	m.collectPromotionEngineKeys(keys, buf)
	for _, engine := range slices.Backward(buf.order) {
		m.engineToRequestKeys.Get(engine)
	}
}

// collectPromotionEngineKeys collects unique mappings in reverse promotion order.
// The caller holds m.mu; walking backwards retains each engine's last occurrence.
func (m *InMemoryIndex) collectPromotionEngineKeys(keys []BlockHash, buf *promotionBuffer) {
	appendOnce := func(engine BlockHash) {
		if _, found := buf.seen[engine]; !found {
			buf.seen[engine] = struct{}{}
			buf.order = append(buf.order, engine)
		}
	}
	for _, key := range slices.Backward(keys) {
		for _, engines := range m.owners[key] {
			for engine := range engines {
				for peer := range m.constituents[engine] {
					if peer != engine {
						appendOnce(peer)
					}
				}
				appendOnce(engine)
			}
		}
	}
}

// Add adds a set of engineKeys/requestKeys and their associated pod entries to the index backend.
// If engineKeys is nil, only requestKey -> PodEntry mappings are created (no engineKey -> requestKey mapping).
// This is used for speculative entries where engine keys are not yet known.
// Geometry identifies canonical boundaries for sub-canonical engine blocks.
func (m *InMemoryIndex) Add(ctx context.Context, engineKeys, requestKeys []BlockHash, entries []PodEntry, geometry ...EngineGeometry) error {
	if len(requestKeys) == 0 || len(entries) == 0 {
		return fmt.Errorf("no keys or entries provided for adding to index")
	}

	// Intern once per call, before anything is written: a rejected batch
	// leaves no mapping and no ordinal behind. The same records apply to
	// every request key.
	records, err := m.internRecords(entries)
	if err != nil {
		return err
	}

	// Serialize mapping invalidation with residency insertion.
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.addLocked(ctx, engineKeys, requestKeys, records, nil, geometry...)
}

// AddByEngineKeys holds the invalidation lock through mapping resolution and insertion.
func (m *InMemoryIndex) AddByEngineKeys(ctx context.Context, engineKeys []BlockHash, entries []PodEntry) (int, error) {
	if len(engineKeys) == 0 || len(entries) == 0 {
		return 0, nil
	}
	records, err := m.internRecords(entries)
	if err != nil {
		return 0, err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	seen := sets.New[BlockHash]()
	var requestKeys []BlockHash
	pending := make(map[BlockHash]sets.Set[BlockHash])
	for _, key := range engineKeys {
		group := m.constituents[key]
		complete := true
		for peer := range group {
			if !m.engineToRequestKeys.Contains(peer) {
				complete = false
				break
			}
		}
		if !complete {
			continue
		}
		mappedKeys, found := m.engineToRequestKeys.Get(key)
		if !found || len(mappedKeys) == 0 || mappedKeys[len(mappedKeys)-1] == EmptyBlockHash {
			continue
		}
		for _, requestKey := range mappedKeys {
			if requestKey == EmptyBlockHash {
				continue
			}
			if pending[requestKey] == nil {
				pending[requestKey] = sets.New[BlockHash]()
			}
			pending[requestKey].Insert(key)
			// A boundary names the canonical block, but any constituent can invalidate it.
			for peer := range group {
				pending[requestKey].Insert(peer)
			}
			if !seen.Has(requestKey) {
				seen.Insert(requestKey)
				requestKeys = append(requestKeys, requestKey)
			}
		}
	}
	if len(requestKeys) == 0 {
		return 0, nil
	}
	if err := m.addLocked(ctx, nil, requestKeys, records, pending); err != nil {
		return 0, err
	}
	return len(requestKeys), nil
}

func (m *InMemoryIndex) addLocked(ctx context.Context, engineKeys, requestKeys []BlockHash, records []EntryRef, pending map[BlockHash]sets.Set[BlockHash], geometry ...EngineGeometry) error {
	traceLogger := log.FromContext(ctx).V(logging.TRACE).WithName("kvblock.InMemoryIndex.Add")
	var unmappedRequestKeys map[BlockHash]struct{}

	// Build engine->request mappings when engine keys are provided.
	// The ratio of array lengths determines the mapping type:
	//   equal  (4 eng, 4 req) -> 1:1   E0->R0, E1->R1, ...
	//   many:1 (4 eng, 1 req) -> E0->R0, E1->R0, E2->R0, E3->R0
	//   1:many (1 eng, 4 req) -> E0->[R0, R1, R2, R3]
	if engineKeys != nil {
		pending = make(map[BlockHash]sets.Set[BlockHash])
		mappings := engineToRequestMapping(engineKeys, requestKeys, geometry...)
		evicted := false
		for ek, rks := range mappings {
			if previous, found := m.engineToRequestKeys.Peek(ek); found && !slices.Equal(previous, rks) {
				m.releaseEngine(ek)
			}
			evicted = m.engineToRequestKeys.Add(ek, rks) || evicted
			for _, rk := range rks {
				if rk == EmptyBlockHash {
					continue
				}
				if pending[rk] == nil {
					pending[rk] = sets.New[BlockHash]()
				}
				pending[rk].Insert(ek)
			}
		}
		if len(engineKeys) > len(requestKeys) {
			groups := make(map[BlockHash]sets.Set[BlockHash])
			for engine, keys := range mappings {
				if groups[keys[0]] == nil {
					groups[keys[0]] = sets.New[BlockHash]()
				}
				groups[keys[0]].Insert(engine)
			}
			for _, group := range groups {
				for engine := range group {
					if m.engineToRequestKeys.Contains(engine) {
						m.constituents[engine] = group
					}
				}
			}
		}
		// Do not reinsert residency whose mapping expired while admitting the batch.
		if evicted {
			for ek, rks := range mappings {
				if m.engineToRequestKeys.Contains(ek) {
					continue
				}
				if unmappedRequestKeys == nil {
					unmappedRequestKeys = make(map[BlockHash]struct{})
				}
				for _, rk := range rks {
					unmappedRequestKeys[rk] = struct{}{}
				}
			}
		}
	}

	// Store requestKey -> PodCache mappings for all request keys.
	for _, requestKey := range requestKeys {
		if _, unmapped := unmappedRequestKeys[requestKey]; unmapped {
			continue
		}
		podCache, found := m.data.Get(requestKey)
		if !found {
			newPodCache := &PodCache{capacity: m.podCacheSize}

			// Try to add, but use existing if another thread added it first
			// This is a bounded retry (1) - not perfectly safe but for practical use-cases and scenarios
			// this should be sufficient
			contains, _ := m.data.ContainsOrAdd(requestKey, newPodCache)
			if contains {
				podCache, found = m.data.Get(requestKey)
				if !found { // Extremely irregular workload pattern - key evicted
					m.data.Add(requestKey, newPodCache)
					podCache = newPodCache
				}
			} else {
				// We successfully added our cache
				podCache = newPodCache
			}
		}

		delta, truncated, slots := podCache.addAll(records)
		m.entries.Add(int64(delta))
		m.entrySlots.Add(int64(slots))
		if truncated > 0 {
			m.truncated.Add(int64(truncated))
			metrics.IndexTruncatedEntries.Add(float64(truncated))
		}
		for engine := range pending[requestKey] {
			if m.engineToRequestKeys.Contains(engine) {
				m.addOwners(engine, requestKey, records)
			}
		}
		if truncated > 0 {
			m.pruneOwners(requestKey, podCache)
		}

		if traceLogger.Enabled() {
			traceLogger.Info("added pods to key", "requestKey", requestKey, "pods", records)
		}
	}

	m.reportResidency()
	return nil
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

	m.mu.Lock()
	defer m.mu.Unlock()
	switch keyType {
	case EngineKey:
		for _, key := range keys {
			requestKeys, found := m.engineToRequestKeys.Peek(key)
			if !found {
				continue
			}
			for _, rk := range requestKeys {
				var remove []PodEntry
				for _, entry := range entries {
					m.removeDependentOwners(key, rk, entry)
					if len(m.owners[rk][entry]) == 0 {
						remove = append(remove, entry)
					}
				}
				m.evictPodsFromRequestKey(rk, key, remove, evictionsEmpty, traceLogger)
			}
			keepMapping := len(m.engineEntries[key]) > 0
			for _, rk := range requestKeys {
				if pc, found := m.data.Peek(rk); found {
					pc.mu.Lock()
					for _, record := range pc.entries {
						if len(m.owners[rk][record.PodEntry]) == 0 {
							keepMapping = true
						}
					}
					pc.mu.Unlock()
				}
			}
			if !keepMapping {
				m.engineToRequestKeys.Remove(key)
			}
		}
		m.reportResidency()
		return nil
	case RequestKey:
		for _, key := range keys {
			for _, entry := range entries {
				for engine := range m.owners[key][entry] {
					m.removeOwner(engine, key, entry)
				}
			}
			m.evictPodsFromRequestKey(key, EmptyBlockHash, entries, evictionsEmpty, traceLogger)
		}
		m.reportResidency()
		return nil
	default:
		return fmt.Errorf("unknown key type: %d", keyType)
	}
}

// evictPodsFromRequestKey removes the given pod entries from a single request key's cache.
// If the cache becomes empty, the request key is removed from the index.
// The caller holds m.mu.
func (m *InMemoryIndex) evictPodsFromRequestKey(requestKey, engineKey BlockHash, entries []PodEntry, cause prometheus.Counter, traceLogger logr.Logger) {
	podCache, found := m.data.Peek(requestKey)
	if !found || podCache == nil {
		traceLogger.Info("requestKey not found in index, nothing to evict", "requestKey", requestKey, "engineKey", engineKey)
		return
	}

	removedEntries, isEmpty := podCache.removeAll(entries)
	m.entries.Add(-int64(removedEntries))

	traceLogger.Info("evicted pods from key", "requestKey", requestKey, "engineKey", engineKey, "pods", entries)

	if !isEmpty {
		return
	}

	if m.removeIfEmptyLocked(requestKey, cause) && traceLogger.Enabled() {
		traceLogger.Info("removed requestKey from index as no pods remain", "requestKey", requestKey)
	}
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
	podCache.mu.Lock()
	empty := len(podCache.entries) == 0
	podCache.mu.Unlock()
	if !empty {
		return false
	}
	// podCache.mu is released before the removal because data.Remove fires
	// the eviction callback, which drains the cache under that lock.
	// The cache cannot gain entries in between: Add holds m.mu across its
	// inserts, and the caller holds m.mu here.
	m.data.Remove(requestKey)
	cause.Inc()
	return true
}

// Clear removes every entry for the pod from the index, across all device tiers.
// O(N) over the index for a pod it has held, and O(1) for a pod it never held.
// Clear serializes ownership cleanup with Add and Evict in chunks of keys.
// Reads acquire the ownership lock only when promoting recency.
//
// Context cancellation does not interrupt Clear.
//
// The engineKey->requestKey mapping (engineToRequestKeys) is intentionally left
// untouched: it is LRU-bounded, self-heals when the pod re-Adds the same prefixes,
// and any stale mapping resolves to an emptied request key that correctly breaks
// the prefix chain in Lookup.
func (m *InMemoryIndex) Clear(ctx context.Context, podIdentifier string) error {
	traceLogger := log.FromContext(ctx).V(logging.TRACE).WithName("kvblock.InMemoryIndex.Clear")

	start := time.Now()

	// A pod is interned by its first Add and never released.
	m.pods.mu.Lock()
	_, interned := m.pods.ids[podIdentifier]
	m.pods.mu.Unlock()
	if !interned {
		return nil
	}

	const clearChunkSize = 1024
	for chunk := range slices.Chunk(m.data.Keys(), clearChunkSize) {
		m.mu.Lock()
		for _, requestKey := range chunk {
			// Peek so a clear does not promote LRU recency on keys it scans.
			podCache, found := m.data.Peek(requestKey)
			if !found || podCache == nil {
				continue
			}
			matched := podCache.matching(podIdentifier)
			for _, entry := range matched {
				for engine := range m.owners[requestKey][entry] {
					m.removeOwner(engine, requestKey, entry)
				}
			}
			if len(matched) > 0 {
				m.evictPodsFromRequestKey(requestKey, EmptyBlockHash, matched, evictionsClear, traceLogger)
			}
		}
		m.mu.Unlock()
	}

	metrics.IndexClearDuration.Observe(time.Since(start).Seconds())
	m.reportResidency()
	traceLogger.Info("cleared pod from index", "pod", podIdentifier)
	return nil
}

// GetRequestKey returns the last request key (highest index in the chain) associated with the given engineKey.
// This is what Pool uses for parent hash resolution.
// Returns an error if the engineKey mapping is missing (e.g., already evicted).
func (m *InMemoryIndex) GetRequestKey(ctx context.Context, engineKey BlockHash) (BlockHash, error) {
	rks, found := m.engineToRequestKeys.Get(engineKey)
	if !found || len(rks) == 0 {
		return EmptyBlockHash, fmt.Errorf("engine key not found: %s", engineKey.String())
	}
	if rks[len(rks)-1] == EmptyBlockHash {
		return EmptyBlockHash, fmt.Errorf("engine key %s ends inside a canonical block", engineKey.String())
	}
	return rks[len(rks)-1], nil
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

// addOwners records idempotent engine references. Callers hold mu.
func (m *InMemoryIndex) addOwners(engine, request BlockHash, records []EntryRef) {
	for _, record := range records {
		if record.Speculative {
			continue
		}
		entry := record.PodEntry
		if m.owners[request] == nil {
			m.owners[request] = make(map[PodEntry]sets.Set[BlockHash])
		}
		if m.owners[request][entry] == nil {
			m.owners[request][entry] = sets.New[BlockHash]()
		}
		m.owners[request][entry].Insert(engine)
		if m.engineEntries[engine] == nil {
			m.engineEntries[engine] = make(map[BlockHash]sets.Set[PodEntry])
		}
		if m.engineEntries[engine][request] == nil {
			m.engineEntries[engine][request] = sets.New[PodEntry]()
		}
		m.engineEntries[engine][request].Insert(entry)
	}
}

func (m *InMemoryIndex) removeOwner(engine, request BlockHash, entry PodEntry) {
	delete(m.owners[request][entry], engine)
	if len(m.owners[request][entry]) == 0 {
		delete(m.owners[request], entry)
	}
	if len(m.owners[request]) == 0 {
		delete(m.owners, request)
	}
	delete(m.engineEntries[engine][request], entry)
	if len(m.engineEntries[engine][request]) == 0 {
		delete(m.engineEntries[engine], request)
	}
	if len(m.engineEntries[engine]) == 0 {
		delete(m.engineEntries, engine)
	}
}

func (m *InMemoryIndex) forgetRequestOwners(request BlockHash) {
	for entry, engines := range m.owners[request] {
		for engine := range engines {
			m.removeOwner(engine, request, entry)
		}
	}
}

// releaseEngine removes only entries with no surviving engine owner.
func (m *InMemoryIndex) releaseEngine(engine BlockHash) {
	for request, entries := range m.engineEntries[engine] {
		var remove []PodEntry
		for entry := range entries {
			m.removeDependentOwners(engine, request, entry)
			if len(m.owners[request][entry]) == 0 {
				remove = append(remove, entry)
			}
		}
		if pc, found := m.data.Peek(request); found {
			removed, empty := pc.removeAll(remove)
			m.entries.Add(-int64(removed))
			if empty {
				m.data.Remove(request)
				evictionsEmpty.Inc()
			}
		}
	}
	if m.constituents[engine] != nil {
		delete(m.constituents, engine)
	}

}

// Per-key entry eviction must not leave ownership that can preserve a later insertion.
func (m *InMemoryIndex) pruneOwners(request BlockHash, pc *PodCache) {
	pc.mu.Lock()
	defer pc.mu.Unlock()
	for entry, engines := range m.owners[request] {
		present := false
		for _, record := range pc.entries {
			if record.PodEntry == entry {
				present = true
				break
			}
		}
		if !present {
			for engine := range engines {
				m.removeOwner(engine, request, entry)
			}
		}
	}
}

// Losing any constituent invalidates its canonical entry; siblings in a 1:many
// split remain independent owners.
func (m *InMemoryIndex) removeDependentOwners(engine, request BlockHash, entry PodEntry) {
	if group := m.constituents[engine]; group != nil {
		for peer := range group {
			m.removeOwner(peer, request, entry)
		}
	} else {
		m.removeOwner(engine, request, entry)
	}
}
