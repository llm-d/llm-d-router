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

package kvcache

import (
	"cmp"
	"context"
	"math"
	"slices"
	"sync"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/trace"
	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

// SpeculativeTier is the tier name under which speculative entries count in
// PodMatch.BlocksByTier. Speculative entries carry no engine-reported device
// tier; an entry whose device tier is reported under this name counts in the
// same chain. A SpeculativeIndex hint counts as a speculative entry at every
// key it covers.
const SpeculativeTier = "speculative"

// speculativeTierWeight scores speculative entries when the speculative tier
// has no configured weight.
const speculativeTierWeight = 1.0

// unknownTierWeight scores blocks held in a tier without a configured weight.
const unknownTierWeight = 0.0

// matchCancellationMask paces context-cancellation checks over key
// positions: positions where pos&mask == 0 poll ctx.Err().
const matchCancellationMask = 255

// PodMatch is one pod's prefix match for a key sequence. All values cover
// the contiguous chain of keys the pod holds, counted from the first key.
type PodMatch struct {
	// WeightedScore sums, per block of the chain, the highest device-tier
	// weight among the pod's entries for that block. Tiers without a
	// configured weight count unknownTierWeight; speculative entries count
	// speculativeTierWeight unless the speculative tier is configured.
	WeightedScore float64
	// MatchedBlocks is the chain length in blocks, regardless of tier.
	MatchedBlocks int
	// ConfirmedBlocks is the chain length in blocks counting only keys the
	// pod holds in an engine-reported device tier; the tier may change from
	// block to block. Speculative entries end the chain.
	ConfirmedBlocks int
	// BlocksByTier is the per-tier chain length: a tier counts a block only
	// while the pod holds every previous block in that same tier.
	// Speculative entries count under SpeculativeTier. Never nil.
	BlocksByTier map[string]int
}

// MatchBlockKeys runs the prefix matcher over keys for the pods in podFilter
// (every pod when empty) and returns one PodMatch per pod that holds the
// first key or is hinted for it. Empty keys match nothing. The matcher walks
// the index when the backend is a kvblock.KeyWalker and otherwise
// materializes Lookup; both feed the same accumulator.
func (k *Indexer) MatchBlockKeys(ctx context.Context, keys []kvblock.BlockHash,
	podFilter sets.Set[string],
) (map[string]PodMatch, error) {
	if len(keys) == 0 {
		return map[string]PodMatch{}, nil
	}

	// Read freshness before the span opens: OTel takes links at span creation,
	// so a link to the event processing that filled the index for these pods
	// cannot be added once matching is under way. An empty filter means every
	// pod is a candidate, which is how Observe reads an empty set.
	freshness := k.eventFreshness.Observe(podFilter)

	tracer := tracing.Tracer(TracerScope)
	ctx, span := tracer.Start(ctx, "match_block_keys",
		trace.WithSpanKind(trace.SpanKindInternal),
		trace.WithLinks(freshness.Links...),
	)
	defer span.End()
	attrs := []attribute.KeyValue{
		semconv.LLMDKVCachePrefixMatchKeyCount(len(keys)),
		semconv.LLMDKVCachePrefixMatchPodFilterCount(podFilter.Len()),
		semconv.LLMDKVCachePrefixMatchWalked(k.keyWalker != nil),
	}
	// A pod that has never applied an event has no age to report, so the
	// attribute is absent rather than zero, which would read as a fresh index.
	if freshness.Known > 0 {
		attrs = append(attrs, semconv.LLMDKVCacheIndexFreshnessMaxAgeSeconds(freshness.MaxAge.Seconds()))
	}
	span.SetAttributes(attrs...)

	var hints map[string]int
	if k.speculative != nil {
		hints = k.speculative.Match(keys, podFilter)
	}

	var matches map[string]PodMatch
	var err error
	if k.keyWalker != nil {
		matches, err = matchWalk(ctx, k.keyWalker, keys, k.tierScoring, podFilter, hints)
	} else {
		matches, err = matchLookup(ctx, k.kvBlockIndex, keys, k.tierScoring, podFilter, hints)
	}
	if err != nil {
		span.SetStatus(codes.Error, err.Error())
		return nil, err
	}

	blocksFound := maxMatchedBlocks(matches)
	if k.recordHits {
		metrics.MaxPodHitCount.Add(float64(blocksFound))
		metrics.LookupHits.Add(float64(blocksFound))
	}
	span.SetAttributes(
		semconv.LLMDKVCachePrefixMatchPodsMatched(len(matches)),
		semconv.LLMDKVCachePrefixMatchLongestChain(blocksFound),
	)
	return matches, nil
}

// maxMatchedBlocks returns the longest chain among matches.
func maxMatchedBlocks(matches map[string]PodMatch) int {
	longest := 0
	for _, m := range matches {
		if m.MatchedBlocks > longest {
			longest = m.MatchedBlocks
		}
	}
	return longest
}

// matchWalk feeds the accumulator from an ordered index walk. The walk ends
// at the first key with neither entries nor a hint, or once no chain is
// alive.
func matchWalk(ctx context.Context, walker kvblock.KeyWalker, keys []kvblock.BlockHash,
	ts tierScoring, filter sets.Set[string], hints map[string]int,
) (map[string]PodMatch, error) {
	acc := acquireAccumulator(ts, filter, hints)
	defer releaseAccumulator(acc)
	acc.ordinalResolver = walker

	err := walker.WalkKeys(ctx, keys, func(pos int, found bool, entries []kvblock.EntryRef) bool {
		return ((found && len(entries) > 0) || acc.hinted(pos)) && acc.key(entries)
	})
	if err != nil {
		return nil, err
	}
	return acc.result(), nil
}

// matchLookup feeds the accumulator from a materialized Lookup result, for
// backends without the walk capability. Lookup returns nothing past the
// first key the index lacks, so beyond that key only hints extend a chain.
//
// A filtered Lookup also ends at a key that only excluded pods hold, which a
// hint may cover. With hints the lookup is therefore unfiltered, and the
// accumulator applies the filter.
func matchLookup(ctx context.Context, index kvblock.Index, keys []kvblock.BlockHash,
	ts tierScoring, filter sets.Set[string], hints map[string]int,
) (map[string]PodMatch, error) {
	lookupFilter := filter
	if len(hints) > 0 {
		lookupFilter = nil
	}
	keyToPods, err := index.Lookup(ctx, keys, lookupFilter)
	if err != nil {
		return nil, err
	}
	return matchMaterialized(ctx, keys, keyToPods, ts, filter, hints)
}

// matchMaterialized feeds the accumulator from a Lookup result, walking keys
// in order and stopping at the first key with neither entries nor a hint.
// Pod and tier ordinals are assigned per call, since materialized entries
// carry none.
func matchMaterialized(ctx context.Context, keys []kvblock.BlockHash,
	keyToPods map[kvblock.BlockHash][]kvblock.PodEntry,
	ts tierScoring, filter sets.Set[string], hints map[string]int,
) (map[string]PodMatch, error) {
	acc := acquireAccumulator(ts, filter, hints)
	defer releaseAccumulator(acc)

	refs := acc.refs[:0]
	defer func() {
		clear(refs[:cap(refs)])
		acc.refs = refs[:0]
	}()

	for pos, key := range keys {
		if pos&matchCancellationMask == 0 && ctx.Err() != nil {
			return nil, ctx.Err()
		}
		entries := keyToPods[key]
		if len(entries) == 0 && !acc.hinted(pos) {
			break
		}
		// Keys along a cached prefix usually hold the same entries in the same
		// order. Reuse matching prefix ordinals in place, and fold a full
		// repeat directly into pendingRun.
		same := !acc.first && len(entries) == len(refs)
		j := 0
		for ; j < len(entries) && j < len(refs); j++ {
			e, r := &entries[j], &refs[j]
			if e.PodIdentifier != acc.podName(r) || e.DeviceTier != acc.tierName(r) || e.Speculative != r.Speculative {
				same = false
				break
			}
		}
		if same && !acc.hintEnds() {
			acc.repeat()
			continue
		}
		refs = refs[:j]
		for ; j < len(entries); j++ {
			e := entries[j]
			refs = append(refs, kvblock.EntryRef{
				EntryAttrs:  e.EntryAttrs,
				PodOrdinal:  acc.podOrdinal(e.PodIdentifier),
				TierOrdinal: acc.tierOrdinal(e.DeviceTier),
			})
		}
		if !acc.key(refs) {
			break
		}
	}
	// Cancellation is sampled at checkpoints along the keys and once more at
	// completion, so a cancelled request never reports a match.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return acc.result(), nil
}

// ordinalTable assigns dense ordinals to names in first-seen order.
type ordinalTable map[string]uint32

func (t ordinalTable) of(name string) uint32 {
	if id, ok := t[name]; ok {
		return id
	}
	id := clampOrdinal(len(t))
	t[name] = id
	return id
}

// tierNameOrdinal pairs a device-tier name with its request-local ordinal.
type tierNameOrdinal struct {
	name    string
	ordinal uint32
}

// clampOrdinal bounds a table size below the math.MaxUint32 sentinel that
// speculativeTierOrdinal reserves, so a table that somehow grew that large
// cannot collide with it.
func clampOrdinal(n int) uint32 {
	if n > math.MaxUint32-1 {
		n = math.MaxUint32 - 1
	}
	return uint32(n)
}

// speculativeTierOrdinal keys the speculative per-tier chain. Feeders assign
// tier ordinals from zero, so the top of the range never collides.
const speculativeTierOrdinal = math.MaxUint32

// slotRef maps one pod ordinal to a request-local slot.
type slotRef struct {
	ordinal uint32
	slot    int32 // slot index plus one; zero marks an empty bucket
}

// slotTable is an open-addressed map from pod ordinal to request-local slot.
// It is sized by the first key's entry count, so request state scales with
// the live candidates rather than with every ordinal an index ever assigned.
type slotTable struct {
	buckets []slotRef
	mask    uint32
}

func (t *slotTable) reset(numEntries int) {
	// Capping growth at 1<<31 keeps size-1 well within uint32 range, so the
	// mask conversion below never truncates.
	size := 2
	for size < numEntries*2 && size < 1<<31 {
		size <<= 1
	}
	if cap(t.buckets) < size {
		t.buckets = make([]slotRef, size)
	} else {
		t.buckets = t.buckets[:size]
		clear(t.buckets)
	}
	if size-1 > math.MaxUint32 {
		size = math.MaxUint32 + 1
	}
	t.mask = uint32(size - 1)
}

func (t *slotTable) lookup(ordinal uint32) (int32, bool) {
	i := ordinal * 2654435761 & t.mask
	for {
		b := t.buckets[i]
		if b.slot == 0 {
			return 0, false
		}
		if b.ordinal == ordinal {
			return b.slot - 1, true
		}
		i = (i + 1) & t.mask
	}
}

func (t *slotTable) insert(ordinal uint32, slot int32) {
	i := ordinal * 2654435761 & t.mask
	for t.buckets[i].slot != 0 {
		i = (i + 1) & t.mask
	}
	t.buckets[i] = slotRef{ordinal: ordinal, slot: slot + 1}
}

// tierChain tracks one tier's contiguous prefix for a candidate pod.
type tierChain struct {
	ordinal uint32
	name    string
	count   int
	// seen is the key stamp of the last key where the pod held this tier.
	seen  uint32
	alive bool
}

// tierInfo is one tier's request-local record: the name its ordinal resolves
// to, whether that name is the speculative tier, and the weight and primacy
// the tier scores with. It is keyed by the ordinal entries carry, so a tier
// resolves its name once per accumulation rather than once per entry.
type tierInfo struct {
	ordinal uint32
	name    string
	// speculative marks the tier whose name is SpeculativeTier, so entries need not compare tier names.
	speculative bool
	weight      float64
	// primary marks configured tiers without tailOnly and the speculative
	// tier: the tiers whose chains bound where tail-only tiers start to score.
	primary bool
}

// matchSlot is one candidate pod's accumulated state.
type matchSlot struct {
	pod     string
	matched int
	score   float64
	// seen is the key stamp of the last key holding this pod; weight is the
	// weight that key adds to score. primaryWeight and otherWeight are the
	// highest weights among its primary and other entries at that key.
	seen          uint32
	weight        float64
	primaryWeight float64
	otherWeight   float64
	alive         bool
	// primaryAlive tracks the chain of keys held in a primary tier;
	// primarySeen is the key stamp of the last key holding one.
	primarySeen  uint32
	primaryAlive bool
	// confirmed tracks the chain of keys held in a non-speculative tier;
	// confirmedSeen is the key stamp of the last key holding one.
	confirmed      int
	confirmedSeen  uint32
	confirmedAlive bool
	tiers          []tierChain
	tiersBuf       [2]tierChain
}

// prefixAccumulator folds an ordered walk over request keys into per-pod
// prefix matches. It is the single implementation of the matching rules:
// candidates are the pods holding the first key, each chain ends at the
// first key its pod does not hold, duplicate entries for a pod at one key
// take the highest weight, and every tier tracks its own contiguous prefix.
// A hint gives its pod one speculative entry at each of the leading keys it
// covers, under the same rules.
//
// Feeders present each key's entries through key, in key order, and stop at
// the first key with neither entries nor a hint, or once key reports no live
// chain. Ordinals only need to be stable within one accumulation; they key
// request-local tables and never size state, so sparse or large values cost
// nothing.
type prefixAccumulator struct {
	weights  map[string]float64
	tailOnly map[string]bool
	filter   sets.Set[string]

	table    slotTable
	slots    []matchSlot
	active   []int32
	keyStamp uint32
	first    bool

	// prev holds the entry signatures of the last fully folded key; pendingRun
	// counts consecutive matching keys whose slot increments are deferred.
	prev       []entrySig
	pendingRun int

	// hints maps a pod passing filter to the number of leading keys a
	// speculative hint covers for it, and hintReach is the longest of them.
	// hintSlots ties each hinted pod to its slot from the first key on, in
	// order of hint length, and hintLive is the first of them whose hint may
	// reach pos, so a key costs only the hints that cover it. unbound counts
	// the slots no entry has tied to a pod ordinal yet. pos is the position
	// of the next key, pending runs included.
	hints     map[string]int
	hintReach int
	hintSlots []hintSlot
	hintLive  int
	unbound   int
	pos       int

	// tierCache holds a record for every tier seen in this accumulation,
	// scanned linearly: requests see a handful of tiers.
	// specWeight and specPrimary score speculative entries, resolved on first use;
	// the configured maps are fixed for the accumulation.
	tierCache    []tierInfo
	specWeight   float64
	specPrimary  bool
	specResolved bool

	// ordinalResolver resolves the ordinals of walked entries; nil when
	// matchMaterialized assigns them.
	ordinalResolver kvblock.OrdinalResolver

	// Materialized-lookup scratch state, allocated lazily when matchMaterialized
	// runs so walked calls allocate no extra state. podNames is indexed by the
	// ordinals pods assigns; tierOrdinals pairs each tier name with the ordinal
	// it assigns.
	pods         ordinalTable
	podNames     []string
	tierOrdinals []tierNameOrdinal
	refs         []kvblock.EntryRef
}

// hintSlot is one hinted pod's slot and the number of leading keys its hint
// covers. bound reports whether an entry has tied the slot to a pod ordinal.
type hintSlot struct {
	slot   int32
	length int
	bound  bool
}

var accumulatorPool = sync.Pool{New: func() any { return &prefixAccumulator{} }}

func acquireAccumulator(ts tierScoring, filter sets.Set[string], hints map[string]int) *prefixAccumulator {
	a, _ := accumulatorPool.Get().(*prefixAccumulator)
	a.weights, a.tailOnly, a.filter = ts.weights, ts.tailOnly, filter
	a.specResolved = false
	a.hints, a.hintReach, a.hintLive, a.unbound, a.pos = hints, 0, 0, 0, 0
	for _, length := range hints {
		a.hintReach = max(a.hintReach, length)
	}
	a.hintSlots = a.hintSlots[:0]
	a.slots = a.slots[:0]
	a.active = a.active[:0]
	a.keyStamp = 0
	a.first = true
	a.tierCache = a.tierCache[:0]
	a.prev = a.prev[:0]
	a.pendingRun = 0
	if a.pods != nil {
		clear(a.pods)
	}
	a.podNames = a.podNames[:0]
	a.tierOrdinals = a.tierOrdinals[:0]
	return a
}

func releaseAccumulator(a *prefixAccumulator) {
	a.weights, a.tailOnly, a.filter, a.hints, a.ordinalResolver = nil, nil, nil, nil, nil
	for i := range a.slots {
		a.slots[i].pod = ""
		clear(a.slots[i].tiers)
	}
	if a.pods != nil {
		clear(a.pods)
	}
	clear(a.podNames)
	a.podNames = a.podNames[:0]
	clear(a.tierOrdinals)
	a.tierOrdinals = a.tierOrdinals[:0]
	clear(a.tierCache)
	a.tierCache = a.tierCache[:0]
	accumulatorPool.Put(a)
}

func (a *prefixAccumulator) podOrdinal(name string) uint32 {
	if a.pods == nil {
		a.pods = make(ordinalTable, 64)
	}
	n := len(a.pods)
	id := a.pods.of(name)
	if len(a.pods) > n {
		a.podNames = append(a.podNames, name)
	}
	return id
}

// podName returns the pod identifier of ref's pod ordinal.
func (a *prefixAccumulator) podName(ref *kvblock.EntryRef) string {
	if a.ordinalResolver != nil {
		return a.ordinalResolver.PodName(ref.PodOrdinal)
	}
	return a.podNames[ref.PodOrdinal]
}

// tierName returns the device tier of ref's tier ordinal.
func (a *prefixAccumulator) tierName(ref *kvblock.EntryRef) string {
	if a.ordinalResolver != nil {
		return a.ordinalResolver.TierName(ref.TierOrdinal)
	}
	// tierOrdinal assigns each local ordinal its position in tierOrdinals.
	return a.tierOrdinals[ref.TierOrdinal].name
}

func (a *prefixAccumulator) tierOrdinal(name string) uint32 {
	for i := range a.tierOrdinals {
		if a.tierOrdinals[i].name == name {
			return a.tierOrdinals[i].ordinal
		}
	}
	id := clampOrdinal(len(a.tierOrdinals))
	a.tierOrdinals = append(a.tierOrdinals, tierNameOrdinal{name: name, ordinal: id})
	return id
}

// flushRun applies deferred increments from consecutive identical keys.
func (a *prefixAccumulator) flushRun() {
	if a.pendingRun == 0 {
		return
	}
	n := a.pendingRun
	a.pendingRun = 0
	fn := float64(n)
	for _, i := range a.active {
		s := &a.slots[i]
		s.matched += n
		s.score += fn * s.weight
		if s.confirmedAlive {
			s.confirmed += n
		}
		for t := range s.tiers {
			if s.tiers[t].alive {
				s.tiers[t].count += n
			}
		}
	}
}

// key folds one key's entries into the chains and reports whether any chain
// is still alive. entries is borrowed for the duration of the call.
func (a *prefixAccumulator) key(entries []kvblock.EntryRef) bool {
	// When entries match the previous key, every live slot holds this key in
	// the same tiers; batch the increments until the run ends.
	if !a.first && a.samePrev(entries) && !a.hintEnds() {
		a.repeat()
		return len(a.active) > 0
	}
	a.flushRun()
	a.keyStamp++
	if a.first {
		a.table.reset(len(entries) + len(a.hints))
	}
	if cap(a.prev) < len(entries) {
		a.prev = make([]entrySig, len(entries))
	} else {
		a.prev = a.prev[:len(entries)]
	}

	hasFilter := a.filter.Len() > 0
	var prevSig entrySig
	for i := range entries {
		ref := &entries[i]
		sig := sigOf(ref)
		a.prev[i] = sig
		// Another rank of an endpoint just folded at this key adds nothing
		// to its chains.
		if i > 0 && sig == prevSig {
			continue
		}
		prevSig = sig

		s, ok := a.table.lookup(ref.PodOrdinal)
		if !ok {
			switch {
			case !a.first:
				// The first key fixes the candidate set; a pod hinted there
				// without an entry is a candidate its first entry binds.
				if s, ok = a.bindHint(ref); !ok {
					continue
				}
			case hasFilter && !a.filter.Has(a.podName(ref)):
				continue
			default:
				s = a.newSlot(a.podName(ref))
				a.table.insert(ref.PodOrdinal, s)
			}
		}
		slot := &a.slots[s]
		if !a.first && !slot.alive {
			continue
		}

		if ref.Speculative {
			a.foldSpeculative(slot)
			continue
		}
		ti := a.tierOf(ref)
		if ti.speculative {
			a.foldSpeculative(slot)
			continue
		}
		slot.confirmedSeen = a.keyStamp
		a.fold(slot, ti.name, ti.ordinal, ti.weight, ti.primary)
	}
	if len(a.hints) > 0 {
		a.foldHints()
	}
	a.pos++
	return a.endKey()
}

// fold records one entry of tier for slot at the current key.
func (a *prefixAccumulator) fold(slot *matchSlot, tier string, tierOrdinal uint32, w float64, primary bool) {
	if slot.seen != a.keyStamp {
		slot.seen = a.keyStamp
		slot.primaryWeight, slot.otherWeight = 0, 0
	}
	switch {
	case !primary:
		slot.otherWeight = max(slot.otherWeight, w)
	case slot.primarySeen != a.keyStamp:
		slot.primarySeen = a.keyStamp
		slot.primaryWeight = w
	default:
		slot.primaryWeight = max(slot.primaryWeight, w)
	}

	if !a.stampTier(slot, tierOrdinal) && a.first {
		slot.tiers = append(slot.tiers, tierChain{ordinal: tierOrdinal, name: tier, seen: a.keyStamp, alive: true})
	}
}

// foldSpeculative records one speculative entry for slot at the current key.
func (a *prefixAccumulator) foldSpeculative(slot *matchSlot) {
	w, primary := a.speculativeWeight()
	a.fold(slot, SpeculativeTier, speculativeTierOrdinal, w, primary)
}

// foldHints folds a speculative entry into every hinted pod's slot whose hint
// covers the current key. At the first key it ties each hinted pod to the
// slot its entries created, or to a new one.
func (a *prefixAccumulator) foldHints() {
	if a.first {
		// Hinted pods are distinct, so only the slots entries created can
		// already belong to one.
		fromEntries := len(a.slots)
		for pod, length := range a.hints {
			h := hintSlot{slot: -1, length: length, bound: true}
			for i := range a.slots[:fromEntries] {
				if a.slots[i].pod == pod {
					h.slot = int32(i) //#nosec G115 -- newSlot keeps slot indexes within int32
					break
				}
			}
			if h.slot < 0 {
				h.slot, h.bound = a.newSlot(pod), false
				a.unbound++
			}
			a.hintSlots = append(a.hintSlots, h)
		}
		slices.SortFunc(a.hintSlots, func(x, y hintSlot) int { return cmp.Compare(x.length, y.length) })
	}
	for a.hintLive < len(a.hintSlots) && a.hintSlots[a.hintLive].length <= a.pos {
		a.hintLive++
	}
	for i := a.hintLive; i < len(a.hintSlots); i++ {
		a.foldSpeculative(&a.slots[a.hintSlots[i].slot])
	}
}

// bindHint ties ref's pod ordinal to the slot a hint created for that pod at
// the first key, where the pod had no entry.
func (a *prefixAccumulator) bindHint(ref *kvblock.EntryRef) (int32, bool) {
	if a.unbound == 0 {
		return 0, false
	}
	pod := a.podName(ref)
	for i := range a.hintSlots {
		h := &a.hintSlots[i]
		if !h.bound && a.slots[h.slot].pod == pod {
			h.bound = true
			a.unbound--
			a.table.insert(ref.PodOrdinal, h.slot)
			return h.slot, true
		}
	}
	return 0, false
}

// hinted reports whether a hint covers the key at pos.
func (a *prefixAccumulator) hinted(pos int) bool {
	return pos < a.hintReach
}

// hintEnds reports whether a hint covers the previous key and not the next
// one. Such a key cannot join a run: its pod's entries differ from the
// previous key's by the speculative one.
func (a *prefixAccumulator) hintEnds() bool {
	for a.hintLive < len(a.hintSlots) && a.hintSlots[a.hintLive].length < a.pos {
		a.hintLive++
	}
	return a.hintLive < len(a.hintSlots) && a.hintSlots[a.hintLive].length == a.pos
}

// repeat defers the next key's increments: it holds the previous key's
// entries and hints.
func (a *prefixAccumulator) repeat() {
	a.pendingRun++
	a.pos++
}

// entrySig packs the fields of an EntryRef that affect matching into one
// 64-bit word so slice comparisons avoid padded-struct equality helpers.
// Speculative entries map to speculativeTierOrdinal, which clampOrdinal and
// the index interner reserve above normal tier ordinals.
type entrySig uint64

func sigOf(ref *kvblock.EntryRef) entrySig {
	tier := ref.TierOrdinal
	if ref.Speculative {
		tier = speculativeTierOrdinal
	}
	return entrySig(ref.PodOrdinal)<<32 | entrySig(tier)
}

func (a *prefixAccumulator) samePrev(entries []kvblock.EntryRef) bool {
	if len(entries) != len(a.prev) {
		return false
	}
	for i := range entries {
		if sigOf(&entries[i]) != a.prev[i] {
			return false
		}
	}
	return true
}

// stampTier marks tier as held at the current key and reports whether the
// slot tracks that tier.
func (a *prefixAccumulator) stampTier(slot *matchSlot, tierOrdinal uint32) bool {
	for i := range slot.tiers {
		if slot.tiers[i].ordinal == tierOrdinal {
			slot.tiers[i].seen = a.keyStamp
			return true
		}
	}
	return false
}

// endKey closes the current key and reports whether any chain is still
// alive.
func (a *prefixAccumulator) endKey() bool {
	if a.first {
		a.first = false
		othersScore := true
		if len(a.tailOnly) > 0 {
			for i := range a.slots {
				s := &a.slots[i]
				s.primaryAlive = s.primarySeen == a.keyStamp
				othersScore = othersScore && !s.primaryAlive
			}
		}
		for i := range a.slots {
			s := &a.slots[i]
			s.alive = true
			s.weight = s.keyWeight(a.keyStamp, othersScore)
			s.matched, s.score = 1, s.weight
			if s.confirmedSeen == a.keyStamp {
				s.confirmed, s.confirmedAlive = 1, true
			}
			for t := range s.tiers {
				s.tiers[t].count = 1
			}
			a.active = append(a.active, int32(i))
		}
		return len(a.active) > 0
	}

	othersScore := true
	if len(a.tailOnly) > 0 {
		for _, i := range a.active {
			s := &a.slots[i]
			s.primaryAlive = s.primaryAlive && s.seen == a.keyStamp && s.primarySeen == a.keyStamp
			othersScore = othersScore && !s.primaryAlive
		}
	}

	keep := a.active[:0]
	for _, i := range a.active {
		s := &a.slots[i]
		if s.seen != a.keyStamp {
			s.alive = false
			continue // the chain ends at the first key the pod does not hold
		}
		s.weight = s.keyWeight(a.keyStamp, othersScore)
		s.matched++
		s.score += s.weight
		switch {
		case !s.confirmedAlive:
		case s.confirmedSeen == a.keyStamp:
			s.confirmed++
		default:
			s.confirmedAlive = false
		}
		for t := range s.tiers {
			tc := &s.tiers[t]
			switch {
			case !tc.alive:
			case tc.seen == a.keyStamp:
				tc.count++
			default:
				tc.alive = false
			}
		}
		keep = append(keep, i)
	}
	a.active = keep
	return len(a.active) > 0
}

// keyWeight is the weight the current key adds to the slot's score: its
// best primary weight when it holds a primary tier there, and its best other
// weight when othersScore. Other tiers score at every key without tail-only
// tiers, and otherwise only once no candidate's primary chain reaches the
// key.
func (s *matchSlot) keyWeight(keyStamp uint32, othersScore bool) float64 {
	w := 0.0
	if othersScore {
		w = s.otherWeight
	}
	if s.primarySeen == keyStamp {
		w = max(w, s.primaryWeight)
	}
	return w
}

// result materializes the accumulated matches.
func (a *prefixAccumulator) result() map[string]PodMatch {
	a.flushRun()
	out := make(map[string]PodMatch, len(a.slots))
	for i := range a.slots {
		s := &a.slots[i]
		byTier := make(map[string]int, len(s.tiers))
		for _, tc := range s.tiers {
			byTier[tc.name] = tc.count
		}
		out[s.pod] = PodMatch{WeightedScore: s.score, MatchedBlocks: s.matched, ConfirmedBlocks: s.confirmed, BlocksByTier: byTier}
	}
	return out
}

// newSlot appends a candidate, backing its tiers slice with inline storage
// unless a pooled slot already holds a larger backing array.
func (a *prefixAccumulator) newSlot(pod string) int32 {
	n := len(a.slots)
	if n < cap(a.slots) {
		a.slots = a.slots[:n+1]
	} else {
		a.slots = append(a.slots, matchSlot{})
	}
	s := &a.slots[n]
	var tiers []tierChain
	if cap(s.tiers) > len(s.tiersBuf) {
		tiers = s.tiers[:0]
	}
	*s = matchSlot{pod: pod}
	if tiers != nil {
		s.tiers = tiers
	} else {
		s.tiers = s.tiersBuf[:0]
	}
	// Candidate pods per request stay far below the int32 range; clamp
	// defensively so a pathological request cannot wrap the index negative.
	slot := n
	if slot > math.MaxInt32 {
		slot = math.MaxInt32
	}
	return int32(slot)
}

// tierOf returns the record for ref's tier ordinal, resolving the tier's name
// and weight on first sight in this accumulation. The record is valid until
// the next tierOf call.
func (a *prefixAccumulator) tierOf(ref *kvblock.EntryRef) *tierInfo {
	for i := range a.tierCache {
		if a.tierCache[i].ordinal == ref.TierOrdinal {
			return &a.tierCache[i]
		}
	}
	name := a.tierName(ref)
	w, primary := a.tierWeightOf(name)
	a.tierCache = append(a.tierCache, tierInfo{
		ordinal:     ref.TierOrdinal,
		name:        name,
		speculative: name == SpeculativeTier,
		weight:      w,
		primary:     primary,
	})
	return &a.tierCache[len(a.tierCache)-1]
}

// tierWeightOf resolves a tier name's weight and whether it is primary.
func (a *prefixAccumulator) tierWeightOf(name string) (float64, bool) {
	w, primary := unknownTierWeight, false
	if name == SpeculativeTier {
		w, primary = speculativeTierWeight, true
	}
	if configured, ok := a.weights[name]; ok {
		w, primary = configured, !a.tailOnly[name]
	}
	return w, primary
}

// speculativeWeight resolves the weight and primacy of speculative entries on
// first use, so requests without them consult no configured map.
func (a *prefixAccumulator) speculativeWeight() (float64, bool) {
	if !a.specResolved {
		a.specWeight, a.specPrimary = a.tierWeightOf(SpeculativeTier)
		a.specResolved = true
	}
	return a.specWeight, a.specPrimary
}
