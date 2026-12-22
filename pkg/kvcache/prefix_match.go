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
	// while the pod holds every previous block in that same tier, and only in
	// complete engine-retrieval units (see PodEntry.RetrievalSpan).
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

	tracer := tracing.Tracer(TracerScope)
	ctx, span := tracer.Start(ctx, "match_block_keys",
		trace.WithSpanKind(trace.SpanKindInternal),
	)
	defer span.End()
	span.SetAttributes(
		semconv.LLMDKVCachePrefixMatchKeyCount(len(keys)),
		semconv.LLMDKVCachePrefixMatchPodFilterCount(podFilter.Len()),
		semconv.LLMDKVCachePrefixMatchWalked(k.keyWalker != nil),
	)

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
			e, r := &entries[j], &refs[j].PodEntry
			if e.PodIdentifier != r.PodIdentifier || e.DeviceTier != r.DeviceTier || e.Speculative != r.Speculative || e.RetrievalSpan != r.RetrievalSpan {
				same = false
				break
			}
		}
		// Identical span-1 keys can share one increment. A multi-span unit has
		// to visit creditKey on every key, including repeats of the same entries.
		// A hint boundary also breaks the run: the speculative entry is not in
		// entries, so the next key is not the same fold.
		if same && !acc.sawMulti && !podEntriesHaveMultiSpan(entries) && !acc.hintEnds() {
			acc.repeat()
			continue
		}
		if same {
			if !acc.key(refs) {
				break
			}
			continue
		}
		refs = refs[:j]
		for ; j < len(entries); j++ {
			e := entries[j]
			refs = append(refs, kvblock.EntryRef{
				PodEntry:    e,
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
// Retrieval-unit progress lives on unitTrack: BlocksByTier stays broken
// when this tier misses a key, even if a later unit of the same tier completes.
type tierChain struct {
	ordinal uint32
	name    string
	count   int
	// seen is the key stamp of the last key where the pod held this tier.
	seen  uint32
	alive bool
	// seenSpan is the retrieval span observed at the current key.
	seenSpan int
}

// unitTrack follows one tier's retrieval units for the whole prefix.
// A tier that first appears after the opening key, or that starts again
// after a gap, still completes here. That does not extend BlocksByTier.
// pending advances only along the unit's stored offsets, so a fragment of
// one unit cannot join the next unit.
type unitTrack struct {
	ordinal    uint32
	seen       uint32
	seenSpan   int
	seenOffset int
	pending    int
	unitSpan   int
	// weight and primary are the tier's scoring weight at the latest key.
	// An incomplete unit does not fold this weight into the slot.
	weight  float64
	primary bool
	// confirmed is set when the unit is an engine-reported tier.
	confirmed bool
}

// keySnap is one request key's reusable state for a pod. MatchedBlocks,
// ConfirmedBlocks, and WeightedScore cover only the leading run of reusable
// snaps, so a later hit cannot skip an unfinished earlier key.
type keySnap struct {
	reusable  bool
	confirmed bool
	primaryW  float64
	otherW    float64
	weight    float64
}

// tierWeight is one tier's resolved weight, keyed by tier ordinal.
type tierWeight struct {
	ordinal uint32
	weight  float64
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
	// units tracks retrieval-unit progress for every multi-span tier, including
	// tiers that are absent from tiers because they were not on the first key.
	units    []unitTrack
	unitsBuf [2]unitTrack
	// snaps[i] records whether request key i is reusable and the weights
	// seen there. An unfinished multi-span hold leaves reusable false.
	snaps []keySnap
	// keyHoldSpan1 / keyHoldMulti record how the pod holds the current key.
	// MatchedBlocks credits span-1 holds immediately; multi-span-only holds
	// defer credit until a retrieval unit completes.
	keyHoldSpan1 bool
	keyHoldMulti bool
	// keyConfirmedSpan1 is set when a non-speculative span-1 entry holds the
	// current key. Hints and unfinished multi-span entries do not set it.
	keyConfirmedSpan1 bool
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
	// sawMulti is set once any entry in this accumulation belongs to a
	// multi-key retrieval unit. Until then endKey keeps the span-1 path.
	sawMulti bool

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

	// weightCache holds the weight of every tier seen in this accumulation,
	// scanned linearly: requests see a handful of tiers.
	weightCache []tierWeight

	// othersAt[i] reports whether tail-only tiers may score at key i. A
	// completed primary unit clears the keys it covers.
	othersAt []bool
	// primaryDone holds [start, end] ranges of primary units completed on
	// the key being closed.
	primaryDone []int

	// Materialized-lookup scratch state, allocated lazily when matchMaterialized
	// runs so walked calls allocate no extra state.
	pods         ordinalTable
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
	a.hints, a.hintReach, a.hintLive, a.unbound, a.pos = hints, 0, 0, 0, 0
	for _, length := range hints {
		a.hintReach = max(a.hintReach, length)
	}
	a.hintSlots = a.hintSlots[:0]
	a.slots = a.slots[:0]
	a.active = a.active[:0]
	a.keyStamp = 0
	a.first = true
	a.sawMulti = false
	a.weightCache = a.weightCache[:0]
	a.prev = a.prev[:0]
	a.pendingRun = 0
	a.othersAt = a.othersAt[:0]
	a.primaryDone = a.primaryDone[:0]
	if a.pods != nil {
		clear(a.pods)
	}
	a.tierOrdinals = a.tierOrdinals[:0]
	return a
}

func releaseAccumulator(a *prefixAccumulator) {
	a.weights, a.tailOnly, a.filter, a.hints = nil, nil, nil, nil
	for i := range a.slots {
		a.slots[i].pod = ""
		clear(a.slots[i].tiers)
		clear(a.slots[i].units)
		a.slots[i].snaps = a.slots[i].snaps[:0]
	}
	if a.pods != nil {
		clear(a.pods)
	}
	clear(a.tierOrdinals)
	a.tierOrdinals = a.tierOrdinals[:0]
	accumulatorPool.Put(a)
}

func (a *prefixAccumulator) podOrdinal(name string) uint32 {
	if a.pods == nil {
		a.pods = make(ordinalTable, 64)
	}
	return a.pods.of(name)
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
// Only used on the span-1 path; multi-span keys never enter pendingRun.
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
	// the same tiers; batch the increments until the run ends. Skip once any
	// multi-canonical retrieval unit is in play: those keys must go through
	// creditKey so incomplete spans are not scored. A hint boundary also
	// breaks the run, because the speculative entry is not in entries.
	if !a.first && !a.sawMulti && !entriesHaveMultiSpan(entries) && a.samePrev(entries) && !a.hintEnds() {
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
		// to its chains. Retrieval span is part of the identity: a span-4
		// group and a span-1 group of the same pod and tier score differently.
		if i > 0 && sig == prevSig && ref.RetrievalSpan == entries[i-1].RetrievalSpan {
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
			case hasFilter && !a.filter.Has(ref.PodIdentifier):
				continue
			default:
				s = a.newSlot(ref.PodIdentifier)
				a.table.insert(ref.PodOrdinal, s)
			}
		}
		slot := &a.slots[s]
		if !a.first && !slot.alive {
			continue
		}

		tier, tierOrdinal := ref.DeviceTier, ref.TierOrdinal
		if ref.Speculative || ref.DeviceTier == SpeculativeTier {
			tier, tierOrdinal = SpeculativeTier, speculativeTierOrdinal
		}
		a.fold(slot, tier, tierOrdinal, ref.RetrievalSpan, ref.RetrievalOffset)
	}
	if len(a.hints) > 0 {
		a.foldHints()
	}
	a.pos++
	return a.endKey()
}

// fold records one entry of tier for slot at the current key. span is the
// engine retrieval span of that entry; speculative hints pass 1.
func (a *prefixAccumulator) fold(slot *matchSlot, tier string, tierOrdinal uint32, span, offset int) {
	w, primary := a.weightOf(tier, tierOrdinal)
	if slot.seen != a.keyStamp {
		slot.seen = a.keyStamp
		slot.primaryWeight, slot.otherWeight, slot.weight = 0, 0, 0
		slot.keyHoldSpan1 = false
		slot.keyHoldMulti = false
		slot.keyConfirmedSpan1 = false
	}
	if span < 1 {
		span = 1
	}
	// A multi-span tier is not scoreable until its retrieval unit completes.
	// An unfinished primary unit also does not keep tail-only tiers quiet:
	// the pod cannot serve that prefix yet. Confirmed credit waits for the
	// same completion, so a speculative hint cannot turn the unfinished unit
	// into confirmed blocks.
	if span > 1 {
		a.sawMulti = true
		slot.keyHoldMulti = true
		confirmed := tier != SpeculativeTier
		a.noteUnit(slot, tierOrdinal, span, offset, w, primary, confirmed)
	} else {
		slot.keyHoldSpan1 = true
		if tier != SpeculativeTier {
			slot.keyConfirmedSpan1 = true
			slot.confirmedSeen = a.keyStamp
		}
		if w > slot.weight {
			slot.weight = w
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
	}
	if !a.stampTier(slot, tierOrdinal, span) && a.first {
		slot.tiers = append(slot.tiers, tierChain{
			ordinal:  tierOrdinal,
			name:     tier,
			seen:     a.keyStamp,
			alive:    true,
			seenSpan: span,
		})
	}
}

// foldHints folds a speculative entry into every hinted pod's slot whose hint
// covers the current key. At the first key it ties each hinted pod to the
// slot its entries created, or to a new one. Hints are span-1: they are not
// engine retrieval units.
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
		a.fold(&a.slots[a.hintSlots[i].slot], SpeculativeTier, speculativeTierOrdinal, 1, 0)
	}
}

// bindHint ties ref's pod ordinal to the slot a hint created for that pod at
// the first key, where the pod had no entry.
func (a *prefixAccumulator) bindHint(ref *kvblock.EntryRef) (int32, bool) {
	if a.unbound == 0 {
		return 0, false
	}
	for i := range a.hintSlots {
		h := &a.hintSlots[i]
		if !h.bound && a.slots[h.slot].pod == ref.PodIdentifier {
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
	// A later multi-span key rescoring from snaps needs the span-1 prefix
	// that this run already credited.
	if len(a.othersAt) == 0 {
		return
	}
	a.othersAt = append(a.othersAt, a.othersAt[len(a.othersAt)-1])
	pos := a.pos - 1
	for _, i := range a.active {
		s := &a.slots[i]
		if len(s.snaps) == 0 {
			continue
		}
		prev := s.snaps[len(s.snaps)-1]
		s.ensureSnap(pos)
		s.snaps[pos] = prev
	}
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
		span := entries[i].RetrievalSpan
		if span < 1 {
			span = 1
		}
		// prev stores only the pod/tier signature. Span differences are
		// rare on the span-1 run path, which already stops at multi-span
		// entries; compare the stored span via the signature's unused path
		// by rejecting any span other than 1 here.
		if span != 1 {
			return false
		}
	}
	return true
}

func entriesHaveMultiSpan(entries []kvblock.EntryRef) bool {
	for i := range entries {
		if entries[i].RetrievalSpan > 1 {
			return true
		}
	}
	return false
}

func podEntriesHaveMultiSpan(entries []kvblock.PodEntry) bool {
	for i := range entries {
		if entries[i].RetrievalSpan > 1 {
			return true
		}
	}
	return false
}

// noteUnit records that a multi-span tier is held at the current key.
// The tier is tracked even when it is not part of the first-key prefix.
func (a *prefixAccumulator) noteUnit(slot *matchSlot, ordinal uint32, span, offset int, weight float64, primary, confirmed bool) {
	for i := range slot.units {
		if slot.units[i].ordinal == ordinal && slot.units[i].seenSpan == span {
			slot.units[i].seen = a.keyStamp
			slot.units[i].seenSpan = span
			slot.units[i].seenOffset = offset
			slot.units[i].weight = weight
			slot.units[i].primary = primary
			slot.units[i].confirmed = confirmed
			return
		}
	}
	slot.units = append(slot.units, unitTrack{
		ordinal: ordinal, seen: a.keyStamp, seenSpan: span, seenOffset: offset,
		weight: weight, primary: primary, confirmed: confirmed,
	})
}

// stampTier marks tier as held at the current key with the given retrieval
// span and reports whether the slot tracks that tier.
func (a *prefixAccumulator) stampTier(slot *matchSlot, tierOrdinal uint32, span int) bool {
	for i := range slot.tiers {
		if slot.tiers[i].ordinal == tierOrdinal {
			// A span-1 hold of this tier stays independently reusable even
			// when a multi-span group of the same tier is also present.
			if slot.tiers[i].seen != a.keyStamp || slot.tiers[i].seenSpan != 1 {
				slot.tiers[i].seenSpan = span
			}
			slot.tiers[i].seen = a.keyStamp
			return true
		}
	}
	return false
}

// endKey closes the current key and reports whether any chain is still
// alive. Requests whose blocks are all independently retrievable stay on
// endKeyIndependent; the first multi-key retrieval unit switches the rest of
// the accumulation onto creditKey.
func (a *prefixAccumulator) endKey() bool {
	if !a.sawMulti {
		return a.endKeyIndependent()
	}
	// Tail-only tiers stay quiet only while a candidate holds a completed
	// primary chain. An unfinished multi-span primary unit cannot serve the
	// request, so it does not suppress storage. A unit that completes later
	// revokes tail-only weight on the keys it covers.
	othersScore := true
	a.primaryDone = a.primaryDone[:0]
	if a.first {
		a.first = false
		if len(a.tailOnly) > 0 {
			for i := range a.slots {
				s := &a.slots[i]
				s.primaryAlive = s.primarySeen == a.keyStamp
				othersScore = othersScore && !s.primaryAlive
			}
		}
		a.othersAt = append(a.othersAt, othersScore)
		for i := range a.slots {
			s := &a.slots[i]
			s.alive = true
			a.creditKey(s, true, othersScore)
			a.active = append(a.active, int32(i))
		}
		a.revokeCompletedPrimary()
		return len(a.active) > 0
	}

	if len(a.tailOnly) > 0 {
		for _, i := range a.active {
			s := &a.slots[i]
			s.primaryAlive = s.primaryAlive && s.seen == a.keyStamp && s.primarySeen == a.keyStamp
			othersScore = othersScore && !s.primaryAlive
		}
	}
	a.othersAt = append(a.othersAt, othersScore)
	keep := a.active[:0]
	for _, i := range a.active {
		s := &a.slots[i]
		if s.seen != a.keyStamp {
			s.alive = false
			continue // the chain ends at the first key the pod does not hold
		}
		a.creditKey(s, false, othersScore)
		keep = append(keep, i)
	}
	a.active = keep
	a.revokeCompletedPrimary()
	return len(a.active) > 0
}

// endKeyIndependent is the span-1 scoring path: every held key counts.
func (a *prefixAccumulator) endKeyIndependent() bool {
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
		a.recordSpan1(othersScore)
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
	a.recordSpan1(othersScore)
	return len(a.active) > 0
}

// recordSpan1 stores the span-1 credit for the current key so a later
// multi-span key can rescore the prefix without dropping earlier hits.
func (a *prefixAccumulator) recordSpan1(othersScore bool) {
	a.othersAt = append(a.othersAt, othersScore)
	pos := a.pos - 1
	for _, i := range a.active {
		s := &a.slots[i]
		s.ensureSnap(pos)
		snap := &s.snaps[pos]
		snap.reusable = true
		snap.confirmed = s.confirmedSeen == a.keyStamp
		if s.primarySeen == a.keyStamp {
			snap.primaryW = s.primaryWeight
		}
		if othersScore {
			snap.otherW = s.otherWeight
		}
	}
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

// creditKey applies retrieval-span rules for the current key.
//
// A key becomes reusable when the pod holds it through a span-1 entry, or
// when a multi-key retrieval unit completes on its stored offsets. Holding a
// key only through an incomplete unit leaves it unreusable, and MatchedBlocks
// stops at the first unreusable key. A unit completes only for offsets
// 0..span-1 in order. Each completed key keeps the tail-only eligibility
// recorded when that key was walked. ConfirmedBlocks advances only through
// span-1 confirmed entries and completed confirmed units.
//
// BlocksByTier still requires a contiguous per-tier chain among tiers present
// on the first key: a tier that missed an earlier key stays broken.
func (a *prefixAccumulator) creditKey(s *matchSlot, first bool, othersScore bool) {
	a.creditBlocksByTier(s, first)

	type finishedUnit struct {
		ordinal   uint32
		blocks    int
		weight    float64
		primary   bool
		confirmed bool
	}
	var doneBuf [4]finishedUnit
	done := doneBuf[:0]

	for u := range s.units {
		ut := &s.units[u]
		if ut.seen != a.keyStamp {
			if ut.pending > 0 {
				ut.pending = 0
				ut.unitSpan = 0
			}
			continue
		}
		span := ut.seenSpan
		if span < 1 {
			span = 1
		}
		offset := ut.seenOffset
		switch {
		case ut.pending == 0:
			if offset != 0 {
				continue
			}
			ut.unitSpan = span
			ut.pending = 1
		case offset != ut.pending:
			ut.pending = 0
			ut.unitSpan = 0
			if offset == 0 {
				ut.unitSpan = span
				ut.pending = 1
			}
		default:
			ut.pending++
		}
		if ut.pending == ut.unitSpan && ut.unitSpan > 0 {
			done = append(done, finishedUnit{
				ordinal: ut.ordinal, blocks: ut.unitSpan, weight: ut.weight,
				primary: ut.primary, confirmed: ut.confirmed,
			})
			ut.pending = 0
			ut.unitSpan = 0
		}
	}

	pos := a.pos - 1
	s.ensureSnap(pos)
	if s.keyHoldSpan1 {
		snap := &s.snaps[pos]
		snap.reusable = true
		if s.primarySeen == a.keyStamp {
			snap.primaryW = max(snap.primaryW, s.primaryWeight)
		}
		if othersScore {
			snap.otherW = max(snap.otherW, s.otherWeight)
		}
		if s.keyConfirmedSpan1 {
			snap.confirmed = true
		}
	}
	for _, fin := range done {
		noteTierBlocks(s, fin.ordinal, fin.blocks)
		start := pos - fin.blocks + 1
		if start < 0 {
			start = 0
		}
		for p := start; p <= pos; p++ {
			s.ensureSnap(p)
			snap := &s.snaps[p]
			snap.reusable = true
			if fin.primary {
				snap.primaryW = max(snap.primaryW, fin.weight)
			} else if p < len(a.othersAt) && a.othersAt[p] {
				snap.otherW = max(snap.otherW, fin.weight)
			}
			if fin.confirmed {
				snap.confirmed = true
			}
		}
		if fin.primary {
			a.primaryDone = append(a.primaryDone, start, pos)
		}
	}
	s.rescorePrefix(a.othersAt)
}

func (s *matchSlot) ensureSnap(pos int) {
	for len(s.snaps) <= pos {
		s.snaps = append(s.snaps, keySnap{})
	}
}

// rescorePrefix sets matched, confirmed, and score from the leading reusable
// keys. A gap leaves later reusable keys out of the prefix until it fills.
func (s *matchSlot) rescorePrefix(othersAt []bool) {
	s.matched, s.confirmed, s.score = 0, 0, 0
	confirmedOpen := true
	for i := range s.snaps {
		snap := &s.snaps[i]
		if !snap.reusable {
			break
		}
		w := snap.primaryW
		if i < len(othersAt) && othersAt[i] {
			w = max(w, snap.otherW)
		}
		snap.weight = w
		s.matched++
		s.score += w
		if confirmedOpen && snap.confirmed {
			s.confirmed++
		} else {
			confirmedOpen = false
		}
	}
}

// revokeCompletedPrimary drops tail-only weight on keys covered by a primary
// unit that completed on this step, including keys walked before completion.
func (a *prefixAccumulator) revokeCompletedPrimary() {
	if len(a.primaryDone) == 0 || len(a.tailOnly) == 0 {
		return
	}
	for i := 0; i+1 < len(a.primaryDone); i += 2 {
		start, end := a.primaryDone[i], a.primaryDone[i+1]
		for p := start; p <= end && p < len(a.othersAt); p++ {
			a.othersAt[p] = false
		}
	}
	for i := range a.slots {
		a.slots[i].rescorePrefix(a.othersAt)
	}
}

// creditBlocksByTier updates contiguous per-tier counts. Multi-span counts are
// added later, and only for a unit that completes while the chain is still alive.
func (a *prefixAccumulator) creditBlocksByTier(s *matchSlot, first bool) {
	for t := range s.tiers {
		tc := &s.tiers[t]
		heldThisKey := tc.seen == a.keyStamp
		if !heldThisKey {
			if !first && tc.alive {
				tc.alive = false
			}
			continue
		}
		span := tc.seenSpan
		if span < 1 {
			span = 1
		}
		if span != 1 {
			if first {
				tc.alive = true
			}
			continue
		}
		if first {
			tc.count = 1
			tc.alive = true
		} else if tc.alive {
			tc.count++
		}
	}
}

// noteTierBlocks adds a completed unit to BlocksByTier when that tier's
// contiguous prefix is still alive. Tiers that started late, or that already
// broke, are left unchanged.
func noteTierBlocks(s *matchSlot, ordinal uint32, blocks int) {
	if blocks <= 0 {
		return
	}
	for i := range s.tiers {
		if s.tiers[i].ordinal == ordinal && s.tiers[i].alive {
			s.tiers[i].count += blocks
			return
		}
	}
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
	var units []unitTrack
	if cap(s.units) > len(s.unitsBuf) {
		units = s.units[:0]
	}
	snaps := s.snaps[:0]
	*s = matchSlot{pod: pod, snaps: snaps}
	if tiers != nil {
		s.tiers = tiers
	} else {
		s.tiers = s.tiersBuf[:0]
	}
	if units != nil {
		s.units = units
	} else {
		s.units = s.unitsBuf[:0]
	}
	// Candidate pods per request stay far below the int32 range; clamp
	// defensively so a pathological request cannot wrap the index negative.
	slot := n
	if slot > math.MaxInt32 {
		slot = math.MaxInt32
	}
	return int32(slot)
}

// weightOf resolves a tier's weight and whether it is primary, caching by
// ordinal so the configured maps are consulted once per tier per
// accumulation.
func (a *prefixAccumulator) weightOf(tier string, ordinal uint32) (float64, bool) {
	for i := range a.weightCache {
		if a.weightCache[i].ordinal == ordinal {
			return a.weightCache[i].weight, a.weightCache[i].primary
		}
	}
	w, primary := unknownTierWeight, false
	if tier == SpeculativeTier {
		w, primary = speculativeTierWeight, true
	}
	if configured, ok := a.weights[tier]; ok {
		w, primary = configured, !a.tailOnly[tier]
	}
	a.weightCache = append(a.weightCache, tierWeight{ordinal: ordinal, weight: w, primary: primary})
	return w, primary
}
