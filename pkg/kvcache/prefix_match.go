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

	// Under request-key sampling the match probes only the sampled keys, the
	// ones the index can hold; positions carries each probed key's position
	// in the request's full key list, so chain lengths stay in block units.
	keys, positions := k.sampledQueryKeys(keys)
	if len(keys) == 0 {
		return map[string]PodMatch{}, nil
	}

	var matches map[string]PodMatch
	var err error
	if k.keyWalker != nil && k.ordinalResolver != nil {
		matches, err = matchWalk(ctx, k.keyWalker, k.ordinalResolver, keys, positions, k.tierScoring, podFilter, hints)
	} else {
		matches, err = matchLookup(ctx, k.kvBlockIndex, keys, positions, k.tierScoring, podFilter, hints)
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

// sampledQueryKeys filters keys to those passing the index's sampling test,
// returning them with their positions in keys. With sampling off it returns
// keys unfiltered with a nil positions slice.
func (k *Indexer) sampledQueryKeys(keys []kvblock.BlockHash) ([]kvblock.BlockHash, []int) {
	if k.sampleModulus <= 1 {
		return keys, nil
	}
	var sampled []kvblock.BlockHash
	var positions []int
	for i, key := range keys {
		if kvblock.SampledKey(key, k.sampleModulus) {
			sampled = append(sampled, key)
			positions = append(positions, i)
		}
	}
	return sampled, positions
}

// matchWalk feeds the accumulator from an ordered index walk. The walk ends
// at the first key with neither entries nor a hint, or once no chain is
// alive. The resolver inverts the pod filter and the configured tier weights
// into ordinal space once, so the per-entry loop compares integers only; pod
// and tier names are resolved back at result time.
func matchWalk(ctx context.Context, walker kvblock.KeyWalker, resolver kvblock.OrdinalResolver,
	keys []kvblock.BlockHash, positions []int, ts tierScoring, filter sets.Set[string], hints map[string]int,
) (map[string]PodMatch, error) {
	acc := acquireAccumulator(ts, filter, hints)
	defer releaseAccumulator(acc)
	acc.setPositions(positions)
	acc.startWalk(resolver)

	err := walker.WalkKeys(ctx, keys, func(pos int, found bool, entries []kvblock.WalkEntry) bool {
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
	positions []int, ts tierScoring, filter sets.Set[string], hints map[string]int,
) (map[string]PodMatch, error) {
	lookupFilter := filter
	if len(hints) > 0 {
		lookupFilter = nil
	}
	keyToPods, err := index.Lookup(ctx, keys, lookupFilter)
	if err != nil {
		return nil, err
	}
	return matchMaterialized(ctx, keys, positions, keyToPods, ts, filter, hints)
}

// matchMaterialized feeds the accumulator from a Lookup result, walking keys
// in order and stopping at the first key with neither entries nor a hint.
// Pod and tier ordinals are assigned per call, since materialized entries
// carry none; the filter and tier weights stay name-keyed on this path.
func matchMaterialized(ctx context.Context, keys []kvblock.BlockHash, positions []int,
	keyToPods map[kvblock.BlockHash][]kvblock.PodEntry,
	ts tierScoring, filter sets.Set[string], hints map[string]int,
) (map[string]PodMatch, error) {
	acc := acquireAccumulator(ts, filter, hints)
	defer releaseAccumulator(acc)
	acc.setPositions(positions)

	refs := acc.scratch[:0]
	names := acc.names[:0]
	defer func() {
		clear(names[:cap(names)])
		acc.names = names[:0]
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
			e, n := &entries[j], &names[j]
			if e.PodIdentifier != n.pod || e.DeviceTier != n.tier || e.Speculative != refs[j].Speculative {
				same = false
				break
			}
		}
		if same && !acc.hintEnds() {
			acc.batchKey()
			continue
		}
		refs, names = refs[:j], names[:j]
		for ; j < len(entries); j++ {
			e := entries[j]
			refs = append(refs, kvblock.WalkEntry{
				PodOrdinal:  acc.podOrdinal(e.PodIdentifier),
				TierOrdinal: acc.tierOrdinal(e.DeviceTier),
				Speculative: e.Speculative,
			})
			names = append(names, entryNames{pod: e.PodIdentifier, tier: e.DeviceTier})
		}
		acc.names = names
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
// kvblock.ReservedTierOrdinal reserves, so a table that somehow grew that
// large cannot collide with it.
func clampOrdinal(n int) uint32 {
	if n > math.MaxUint32-1 {
		n = math.MaxUint32 - 1
	}
	return uint32(n)
}

// entryNames is one materialized entry's pod and tier names, carried
// parallel to the WalkEntry the materialized feeder builds for it. The
// accumulator reads them only on the materialized path, where the filter
// and configured tier weights stay name-keyed.
type entryNames struct {
	pod  string
	tier string
}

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

// tierChain tracks one tier's contiguous prefix for a candidate pod. The
// tier's name is resolved from the ordinal at result time.
type tierChain struct {
	ordinal uint32
	count   int
	// seen is the key stamp of the last key where the pod held this tier.
	seen  uint32
	alive bool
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
	pod string
	// podOrdinal identifies the slot's pod on the walk path, where names are
	// resolved through the index's resolver at result time.
	podOrdinal uint32
	matched    int
	score      float64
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
	// Walk-path state: resolver inverts names to ordinals once per request,
	// filterOrdinals and ordinalWeights hold the inverted filter and tier
	// weights, and specOrdinal is the index ordinal of a device tier
	// literally named "speculative", which merges into the speculative
	// chain. resolver is nil on the materialized path.
	resolver       kvblock.OrdinalResolver
	filterOrdinals map[uint32]struct{}
	ordinalWeights []tierWeight
	specOrdinal    uint32
	hasSpecOrdinal bool

	// Materialized-path state: string-keyed filter and weights, plus the
	// request-local ordinal tables they are assigned through.
	weights  map[string]float64
	tailOnly map[string]bool
	filter   sets.Set[string]
	pods     ordinalTable

	table    slotTable
	slots    []matchSlot
	active   []int32
	keyStamp uint32
	first    bool

	// scratch is the materialized feeder's entry buffer; the walk path
	// passes its borrowed WalkEntries to key without copying. names is the
	// parallel pod and tier name slice the materialized path maintains.
	scratch []kvblock.WalkEntry
	names   []entryNames

	// prev holds the entry signatures of the last fully folded key; pendingRun
	// counts consecutive matching keys whose slot increments are deferred.
	prev       []entrySig
	pendingRun int

	// hints maps a pod passing filter to the number of leading keys a
	// speculative hint covers for it, and hintReach is the longest of them.
	// hintSlots ties each hinted pod to its slot from the first key on, in
	// order of hint length, and hintLive is the first of them whose hint may
	// reach pos, so a key costs only the hints that cover it. unbound counts
	// the slots no entry has tied to a pod ordinal yet. pos is the original
	// position of the current key.
	hints     map[string]int
	hintReach int
	hintSlots []hintSlot
	hintLive  int
	unbound   int
	pos       int

	// positions holds each folded key's position in the request's full key
	// list; nil when the match probes every key. keyCount counts folded keys
	// and lastPos is the position of the last key whose increments were
	// applied, so a run of keys advances chain lengths by the original-position
	// distance it covers.
	positions []int
	keyCount  int
	lastPos   int

	// weightCache holds the weight of every tier seen in this accumulation,
	// scanned linearly: requests see a handful of tiers.
	weightCache []tierWeight

	// tierOrdinals is the materialized path's request-local tier table.
	tierOrdinals []tierNameOrdinal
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
	a.weightCache = a.weightCache[:0]
	a.prev = a.prev[:0]
	a.pendingRun = 0
	a.positions = nil
	a.keyCount = 0
	a.lastPos = -1
	if a.pods != nil {
		clear(a.pods)
	}
	a.tierOrdinals = a.tierOrdinals[:0]
	return a
}

func releaseAccumulator(a *prefixAccumulator) {
	a.weights, a.tailOnly, a.filter, a.hints = nil, nil, nil, nil
	a.resolver = nil
	a.positions = nil
	clear(a.filterOrdinals)
	a.filterOrdinals = nil
	a.ordinalWeights = nil
	clear(a.names)
	a.names = a.names[:0]
	for i := range a.slots {
		a.slots[i].pod = ""
		clear(a.slots[i].tiers)
	}
	if a.pods != nil {
		clear(a.pods)
	}
	clear(a.tierOrdinals)
	a.tierOrdinals = a.tierOrdinals[:0]
	accumulatorPool.Put(a)
}

// setPositions records the probed keys' positions in the request's full key
// list and resets the folded-key counters. A nil positions slice probes every
// key, so folded index i means position i.
func (a *prefixAccumulator) setPositions(positions []int) {
	a.positions = positions
	a.keyCount = 0
	a.lastPos = -1
}

// batchKey counts one key whose entries repeat the previous key's, folding it
// directly into the pending run. The materialized feeder detects the repeat
// itself and skips rebuilding the entry refs.
func (a *prefixAccumulator) batchKey() {
	a.keyCount++
	a.pendingRun++
	a.pos = a.nextPos()
}

// posOf returns the folded key's position in the request's full key list.
func (a *prefixAccumulator) posOf(i int) int {
	if i < len(a.positions) {
		return a.positions[i]
	}
	return i
}

// nextPos returns the original position of the next key to fold, or, past the
// last probed key, the position just after it.
func (a *prefixAccumulator) nextPos() int {
	if a.positions == nil {
		return a.keyCount
	}
	if a.keyCount < len(a.positions) {
		return a.positions[a.keyCount]
	}
	return a.positions[len(a.positions)-1] + 1
}

// startWalk moves the accumulator to ordinal-keyed request state: the pod
// filter and the configured tier weights are inverted through the index's
// resolver once, so the per-entry loop compares ordinals only.
func (a *prefixAccumulator) startWalk(resolver kvblock.OrdinalResolver) {
	a.resolver = resolver
	if a.filter.Len() > 0 {
		a.filterOrdinals = make(map[uint32]struct{}, a.filter.Len())
		for name := range a.filter {
			if ordinal, ok := resolver.PodOrdinal(name); ok {
				a.filterOrdinals[ordinal] = struct{}{}
			}
		}
	}
	for name, weight := range a.weights {
		if ordinal, ok := resolver.TierOrdinal(name); ok {
			a.ordinalWeights = append(a.ordinalWeights, tierWeight{ordinal: ordinal, weight: weight, primary: !a.tailOnly[name]})
		}
	}
	a.specOrdinal, a.hasSpecOrdinal = resolver.TierOrdinal(SpeculativeTier)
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

// flushRun applies deferred increments from consecutive identical keys. end is
// the folded index of the run's last key; the run advances every live chain
// by the original-position distance from the last applied key to end.
func (a *prefixAccumulator) flushRun(end int) {
	if a.pendingRun == 0 {
		return
	}
	a.pendingRun = 0
	endPos := a.posOf(end)
	span := endPos - a.lastPos
	a.lastPos = endPos
	fn := float64(span)
	for _, i := range a.active {
		s := &a.slots[i]
		s.matched = endPos + 1
		s.score += fn * s.weight
		if s.confirmedAlive {
			s.confirmed += span
		}
		for t := range s.tiers {
			if s.tiers[t].alive {
				s.tiers[t].count += span
			}
		}
	}
}

// key folds one key's entries into the chains and reports whether any chain
// is still alive. entries is borrowed for the duration of the call.
func (a *prefixAccumulator) key(entries []kvblock.WalkEntry) bool {
	a.keyCount++
	// When entries match the previous key, every live slot holds this key in
	// the same tiers; batch the increments until the run ends.
	if !a.first && a.samePrev(entries) && !a.hintEnds() {
		a.repeat()
		return len(a.active) > 0
	}
	// The current key ends any pending run; the run's keys precede it.
	a.flushRun(a.keyCount - 2)
	a.keyStamp++
	if a.first {
		a.table.reset(len(entries) + len(a.hints))
	}
	if cap(a.prev) < len(entries) {
		a.prev = make([]entrySig, len(entries))
	} else {
		a.prev = a.prev[:len(entries)]
	}

	hasFilter := a.filter.Len() > 0 || a.filterOrdinals != nil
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
				if s, ok = a.bindHint(i, ref); !ok {
					continue
				}
			case hasFilter && !a.podAllowed(i, ref):
				continue
			default:
				s = a.newEntrySlot(i, ref)
				a.table.insert(ref.PodOrdinal, s)
			}
		}
		slot := &a.slots[s]
		if !a.first && !slot.alive {
			continue
		}

		tierOrdinal := a.effectiveTier(i, ref)
		if tierOrdinal != kvblock.ReservedTierOrdinal {
			slot.confirmedSeen = a.keyStamp
		}
		// weightOf reads the tier name only on the materialized path; the walk
		// path resolves by ordinal.
		tierName := ""
		if a.resolver == nil {
			tierName = a.names[i].tier
		}
		a.fold(slot, tierOrdinal, tierName)
	}
	if len(a.hints) > 0 {
		a.foldHints()
	}
	a.pos = a.nextPos()
	return a.endKey()
}

// fold records one entry of tierOrdinal for slot at the current key. tierName
// is read only on the materialized path, whose tier weights are name-keyed.
func (a *prefixAccumulator) fold(slot *matchSlot, tierOrdinal uint32, tierName string) {
	w, primary := a.weightOf(tierOrdinal, tierName)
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
		slot.tiers = append(slot.tiers, tierChain{ordinal: tierOrdinal, seen: a.keyStamp, alive: true})
	}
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
			if s, ok := a.entrySlotOf(pod, fromEntries); ok {
				h.slot = s
			}
			if h.slot < 0 {
				h.slot, h.bound = a.newHintSlot(pod), false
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
		a.fold(&a.slots[a.hintSlots[i].slot], kvblock.ReservedTierOrdinal, SpeculativeTier)
	}
}

// entrySlotOf returns the slot a first-key entry created for the named pod:
// through the index's ordinal on the walk path, by name on the materialized
// path.
func (a *prefixAccumulator) entrySlotOf(pod string, fromEntries int) (int32, bool) {
	if a.resolver != nil {
		ordinal, ok := a.resolver.PodOrdinal(pod)
		if !ok {
			return -1, false
		}
		s, ok := a.table.lookup(ordinal)
		if !ok || int(s) >= fromEntries {
			return -1, false
		}
		return s, true
	}
	for i := range a.slots[:fromEntries] {
		if a.slots[i].pod == pod {
			return int32(i), true //#nosec G115 -- newSlot keeps slot indexes within int32
		}
	}
	return -1, false
}

// bindHint ties ref's pod ordinal to the slot a hint created for that pod at
// the first key, where the pod had no entry.
func (a *prefixAccumulator) bindHint(i int, ref *kvblock.WalkEntry) (int32, bool) {
	if a.unbound == 0 {
		return 0, false
	}
	pod := a.podNameAt(i, ref)
	for j := range a.hintSlots {
		h := &a.hintSlots[j]
		if !h.bound && a.slots[h.slot].pod == pod {
			h.bound = true
			a.unbound--
			a.table.insert(ref.PodOrdinal, h.slot)
			return h.slot, true
		}
	}
	return 0, false
}

// podNameAt resolves the entry's pod name: through the index's resolver on the
// walk path, from the parallel name slice on the materialized path. The index
// i addresses the materialized path's name slice.
func (a *prefixAccumulator) podNameAt(i int, ref *kvblock.WalkEntry) string {
	if a.resolver != nil {
		name, _ := a.resolver.PodName(ref.PodOrdinal)
		return name
	}
	return a.names[i].pod
}

// hinted reports whether a hint covers the folded key at pos.
func (a *prefixAccumulator) hinted(pos int) bool {
	return a.posOf(pos) < a.hintReach
}

// hintEnds reports whether a hint covers the previous key and not the current
// one. Such a key cannot join a run: its pod's entries differ from the
// previous key's by the speculative one. Under sampling the two positions can
// be several keys apart, so a hint ends at any length in that span.
func (a *prefixAccumulator) hintEnds() bool {
	prev := -1
	if a.keyCount >= 2 {
		prev = a.posOf(a.keyCount - 2)
	}
	for a.hintLive < len(a.hintSlots) && a.hintSlots[a.hintLive].length <= prev {
		a.hintLive++
	}
	return a.hintLive < len(a.hintSlots) && a.hintSlots[a.hintLive].length <= a.pos
}

// repeat defers the next key's increments: it holds the previous key's
// entries and hints.
func (a *prefixAccumulator) repeat() {
	a.pendingRun++
	a.pos = a.nextPos()
}

// effectiveTier maps an entry's tier to its chain ordinal: the reserved
// ordinal for speculative entries and for a device tier literally named
// "speculative" (matched by name on the materialized path, by the index's
// ordinal for that name on the walk path), the entry's own ordinal
// otherwise.
func (a *prefixAccumulator) effectiveTier(i int, ref *kvblock.WalkEntry) uint32 {
	if ref.Speculative {
		return kvblock.ReservedTierOrdinal
	}
	if a.resolver != nil {
		if a.hasSpecOrdinal && ref.TierOrdinal == a.specOrdinal {
			return kvblock.ReservedTierOrdinal
		}
	} else if a.names[i].tier == SpeculativeTier {
		return kvblock.ReservedTierOrdinal
	}
	return ref.TierOrdinal
}

// podAllowed reports whether the entry's pod passes the request filter: by
// ordinal on the walk path, by name on the materialized path. The index i
// addresses the materialized path's parallel name slice.
func (a *prefixAccumulator) podAllowed(i int, ref *kvblock.WalkEntry) bool {
	if a.resolver != nil {
		_, ok := a.filterOrdinals[ref.PodOrdinal]
		return ok
	}
	return a.filter.Has(a.names[i].pod)
}

// entrySig packs the fields of an entry that affect matching into one
// 64-bit word so slice comparisons avoid padded-struct equality helpers.
// Speculative entries map to kvblock.ReservedTierOrdinal, which clampOrdinal and
// the index interner reserve above normal tier ordinals.
type entrySig uint64

func sigOf(ref *kvblock.WalkEntry) entrySig {
	tier := ref.TierOrdinal
	if ref.Speculative {
		tier = kvblock.ReservedTierOrdinal
	}
	return entrySig(ref.PodOrdinal)<<32 | entrySig(tier)
}

func (a *prefixAccumulator) samePrev(entries []kvblock.WalkEntry) bool {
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
// alive. Chain lengths advance by the original-position distance from the
// last applied key, and matched holds the current key's position plus one.
func (a *prefixAccumulator) endKey() bool {
	endPos := a.posOf(a.keyCount - 1)
	span := endPos - a.lastPos
	a.lastPos = endPos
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
			s.matched, s.score = endPos+1, s.weight*float64(span)
			if s.confirmedSeen == a.keyStamp {
				s.confirmed, s.confirmedAlive = span, true
			}
			for t := range s.tiers {
				s.tiers[t].count = span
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
		s.matched = endPos + 1
		s.score += s.weight * float64(span)
		switch {
		case !s.confirmedAlive:
		case s.confirmedSeen == a.keyStamp:
			s.confirmed += span
		default:
			s.confirmedAlive = false
		}
		for t := range s.tiers {
			tc := &s.tiers[t]
			switch {
			case !tc.alive:
			case tc.seen == a.keyStamp:
				tc.count += span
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

// result materializes the accumulated matches, resolving pod and tier names
// from ordinals on the walk path.
func (a *prefixAccumulator) result() map[string]PodMatch {
	a.flushRun(a.keyCount - 1)
	out := make(map[string]PodMatch, len(a.slots))
	for i := range a.slots {
		s := &a.slots[i]
		pod := s.pod
		if pod == "" && a.resolver != nil {
			// The ordinal came from this index's walk payload; immutability
			// guarantees it resolves.
			pod, _ = a.resolver.PodName(s.podOrdinal)
		}
		byTier := make(map[string]int, len(s.tiers))
		for _, tc := range s.tiers {
			byTier[a.tierNameOf(tc.ordinal)] = tc.count
		}
		out[pod] = PodMatch{WeightedScore: s.score, MatchedBlocks: s.matched, ConfirmedBlocks: s.confirmed, BlocksByTier: byTier}
	}
	return out
}

// tierNameOf resolves a chain ordinal to its tier name: the reserved
// speculative name, the index's name on the walk path, or the materialized
// path's request-local table.
func (a *prefixAccumulator) tierNameOf(ordinal uint32) string {
	if ordinal == kvblock.ReservedTierOrdinal {
		return SpeculativeTier
	}
	if a.resolver != nil {
		name, _ := a.resolver.TierName(ordinal)
		return name
	}
	for i := range a.tierOrdinals {
		if a.tierOrdinals[i].ordinal == ordinal {
			return a.tierOrdinals[i].name
		}
	}
	return ""
}

// newSlot appends a candidate, backing its tiers slice with inline storage
// unless a pooled slot already holds a larger backing array.
func (a *prefixAccumulator) newSlot() int32 {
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
	*s = matchSlot{}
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

// newEntrySlot appends the candidate an entry creates, recording the entry's
// pod ordinal and, on the materialized path, its pod name.
func (a *prefixAccumulator) newEntrySlot(i int, ref *kvblock.WalkEntry) int32 {
	slot := a.newSlot()
	a.slots[slot].podOrdinal = ref.PodOrdinal
	if a.resolver == nil {
		a.slots[slot].pod = a.names[i].pod
	}
	return slot
}

// newHintSlot appends the candidate a speculative hint creates, before any
// entry binds it to a pod ordinal.
func (a *prefixAccumulator) newHintSlot(pod string) int32 {
	slot := a.newSlot()
	a.slots[slot].pod = pod
	return slot
}

// weightOf resolves a chain ordinal's weight and whether it is primary,
// caching by ordinal so the configured maps are consulted once per tier per
// accumulation. On the walk path the resolution is ordinal-keyed against the
// request's inverted configuration; on the materialized path it is
// name-keyed against the entry's tier name.
func (a *prefixAccumulator) weightOf(ordinal uint32, tierName string) (float64, bool) {
	for i := range a.weightCache {
		if a.weightCache[i].ordinal == ordinal {
			return a.weightCache[i].weight, a.weightCache[i].primary
		}
	}
	w, primary := unknownTierWeight, false
	switch {
	case ordinal == kvblock.ReservedTierOrdinal:
		w, primary = speculativeTierWeight, true
		if configured, ok := a.weights[SpeculativeTier]; ok {
			w, primary = configured, !a.tailOnly[SpeculativeTier]
		}
	case a.resolver != nil:
		for i := range a.ordinalWeights {
			if a.ordinalWeights[i].ordinal == ordinal {
				w, primary = a.ordinalWeights[i].weight, a.ordinalWeights[i].primary
				break
			}
		}
	default:
		if configured, ok := a.weights[tierName]; ok {
			w, primary = configured, !a.tailOnly[tierName]
		}
	}
	a.weightCache = append(a.weightCache, tierWeight{ordinal: ordinal, weight: w, primary: primary})
	return w, primary
}
