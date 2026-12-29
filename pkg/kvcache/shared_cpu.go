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
	"context"
	"slices"

	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// SharedCPUReader binds one endpoint to a compatible full-attention pool.
// Pool is the distinct, generation-scoped owner of the CPU entries in the
// index. Both lengths are positive counts of canonical request blocks.
type SharedCPUReader struct {
	Pool           string
	BlocksPerChunk int
	// MinLoadBlocks applies to the part of a load beyond the GPU prefix.
	MinLoadBlocks int
}

// MatchBlockKeysWithSharedCPU uses every complete prompt key to verify CPU
// chunks, but credits at most servable blocks across all tiers. The last key
// can complete a chunk even when the engine recomputes the last prompt token.
// An empty candidate set matches nothing. The caller verifies the single-group
// layout, membership and pool generation before supplying a binding.
func (k *Indexer) MatchBlockKeysWithSharedCPU(ctx context.Context, keys []kvblock.BlockHash, servable int,
	candidates sets.Set[string], readers map[string]SharedCPUReader,
) (map[string]PodMatch, error) {
	if len(candidates) == 0 {
		return map[string]PodMatch{}, nil
	}
	return k.matchBlockKeys(ctx, keys, min(servable, len(keys)), candidates, readers)
}

// blockRun is a half-open interval of consecutive positions in one prompt.
type blockRun struct{ start, end int }

// Most tiers hold a single prefix. Allocate extra runs only after a gap.
type tierRuns struct {
	ref   kvblock.EntryRef
	first blockRun
	more  []blockRun
}

// seek advances to the first run that can still cover pos or a later key.
func (t *tierRuns) seek(pos int) bool {
	for t.first.end <= pos {
		if len(t.more) == 0 {
			return false
		}
		t.first, t.more = t.more[0], t.more[1:]
	}
	return true
}

type podResidency struct {
	tiers               []tierRuns
	privateEnd, loadEnd int
}

// A pod usually has only one or two tiers. Keep group zero and an
// omitted group together, but never join runs from different groups.
func (p *podResidency) add(start, end int, ref *kvblock.EntryRef) {
	if !ref.Speculative && start <= p.privateEnd {
		p.privateEnd = max(p.privateEnd, end)
	}
	for i := range p.tiers {
		t := &p.tiers[i]
		if t.ref.TierOrdinal != ref.TierOrdinal || t.ref.Speculative != ref.Speculative || t.ref.GroupIdx != ref.GroupIdx {
			continue
		}
		last := &t.first
		if n := len(t.more); n > 0 {
			last = &t.more[n-1]
		}
		if last.end >= start {
			last.end = end
		} else {
			t.more = append(t.more, blockRun{start, end})
		}
		return
	}
	if p.tiers == nil {
		p.tiers = make([]tierRuns, 0, 2)
	}
	p.tiers = append(p.tiers, tierRuns{ref: *ref, first: blockRun{start, end}})
}

func (p *podResidency) confirmed(tier string) *tierRuns {
	for i := range p.tiers {
		t := &p.tiers[i]
		if t.ref.DeviceTier == tier && !t.ref.Speculative && t.ref.GroupIdx == 0 {
			return t
		}
	}
	return nil
}

// A chunk that overlaps the GPU prefix still needs every block, including
// the ones the GPU holds. A gap before that chunk does not prevent a load.
// Each reader advances its own copy of the pool cursor.
func (reader SharedCPUReader) loadEnd(gpu int, pool tierRuns) int {
	chunk := reader.BlocksPerChunk
	if !pool.seek(gpu) || pool.first.start > gpu-gpu%chunk {
		return gpu
	}
	end := pool.first.end - pool.first.end%chunk
	if end-gpu < reader.MinLoadBlocks {
		return gpu
	}
	return end
}

func (reader SharedCPUReader) eligible(pod string, candidates sets.Set[string]) bool {
	return candidates.Has(pod) && reader.Pool != "" && !candidates.Has(reader.Pool) &&
		reader.BlocksPerChunk > 0 && reader.MinLoadBlocks > 0
}

func (k *Indexer) matchSharedCPU(ctx context.Context, keys []kvblock.BlockHash, servable int,
	candidates sets.Set[string], readers map[string]SharedCPUReader, hints map[string]int,
) (map[string]PodMatch, error) {
	filter := candidates.Clone()
	for pod, reader := range readers {
		if reader.eligible(pod, candidates) {
			filter.Insert(reader.Pool)
		}
	}
	// Request-local ordinals cover only the candidates and their pools.
	// An index ordinal can be arbitrarily large even for a single reader.
	observed := make([]podResidency, len(filter))
	acc := acquireAccumulator(k.tierScoring, candidates, hints)
	defer func() {
		clear(acc.refs[:cap(acc.refs)])
		acc.refs = acc.refs[:0]
		releaseAccumulator(acc)
	}()
	if err := k.readResidency(ctx, keys, filter, observed, acc); err != nil {
		return nil, err
	}
	prefixes := make(map[string]int, min(len(readers), len(candidates)))
	for pod, reader := range readers {
		if !reader.eligible(pod, candidates) {
			continue
		}
		pool := observed[acc.podOrdinal(reader.Pool)].confirmed(NodeCPUTier)
		if pool == nil {
			continue
		}
		p := &observed[acc.podOrdinal(pod)]
		if prefix := p.bindReader(pod, reader, pool, servable); prefix > 0 {
			prefixes[pod] = prefix
		}
	}
	return matchResidency(ctx, servable, observed, acc, prefixes)
}

// bindReader projects a legal CPU suffix onto the reader. The tier prefix
// starts at zero and can overlap GPU hits or be empty for a suffix-only load.
func (p *podResidency) bindReader(pod string, reader SharedCPUReader, pool *tierRuns, servable int) int {
	local := p.confirmed(GPUTier)
	gpu := 0
	if local != nil && local.first.start == 0 {
		gpu = local.first.end
	}

	// Verify the complete chunk before applying the servable limit.
	end := reader.loadEnd(gpu, *pool)
	// Keep private scoring on a tie. Compare the two independently usable
	// prefixes before allowing a pool hit to displace private GPU runs.
	if min(end, servable) > p.privateEnd {
		// A CPU load cannot resume a later GPU run.
		if local != nil {
			local.first = blockRun{0, gpu}
			local.more = nil
		}
		p.loadEnd = end
		shared := p.confirmed(NodeCPUTier)
		if shared == nil {
			p.tiers = append(p.tiers, tierRuns{})
			shared = &p.tiers[len(p.tiers)-1]
		}
		*shared = tierRuns{first: blockRun{gpu, end}}
		shared.ref.PodIdentifier = pod
		shared.ref.DeviceTier = NodeCPUTier
	}
	return min(servable, reader.loadEnd(0, *pool), end-end%reader.BlocksPerChunk)
}

func (k *Indexer) readResidency(ctx context.Context, keys []kvblock.BlockHash,
	filter sets.Set[string], observed []podResidency, acc *prefixAccumulator,
) error {
	if k.keyWalker != nil {
		return walkResidency(ctx, k.keyWalker, keys, filter, observed, acc)
	}
	lookupFilter := filter
	if len(acc.hints) > 0 {
		lookupFilter = nil
	}
	entries, err := k.kvBlockIndex.Lookup(ctx, keys, lookupFilter)
	if err != nil {
		return err
	}
	for pos, key := range keys {
		if pos&matchCancellationMask == 0 && ctx.Err() != nil {
			return ctx.Err()
		}
		if len(entries[key]) == 0 {
			break
		}
		for _, entry := range entries[key] {
			if filter.Has(entry.PodIdentifier) {
				ref := kvblock.EntryRef{PodEntry: entry, TierOrdinal: acc.tierOrdinal(entry.DeviceTier)}
				observed[acc.podOrdinal(entry.PodIdentifier)].add(pos, pos+1, &ref)
			}
		}
	}
	return ctx.Err()
}

// Consecutive keys often have identical entries. Copy the borrowed entries
// once per run so the filter and residency maps are consulted once per run.
func walkResidency(ctx context.Context, walker kvblock.KeyWalker, keys []kvblock.BlockHash,
	filter sets.Set[string], observed []podResidency, acc *prefixAccumulator,
) error {
	// Map sparse index ordinals to the request's dense pod ordinals.
	// The first scored key resets this table before binding match slots.
	acc.table.reset(len(filter))
	start, end := 0, 0
	flush := func() {
		for i := range acc.refs {
			ref := &acc.refs[i]
			slot, ok := acc.table.lookup(ref.PodOrdinal)
			if !ok {
				if !filter.Has(ref.PodIdentifier) {
					continue
				}
				slot = int32(acc.podOrdinal(ref.PodIdentifier)) //#nosec G115 -- only filtered pods occupy slots.
				acc.table.insert(ref.PodOrdinal, slot)
			}
			observed[slot].add(start, end, ref)
		}
	}
	err := walker.WalkKeys(ctx, keys, func(pos int, found bool, entries []kvblock.EntryRef) bool {
		if !sameResidency(acc.refs, entries) {
			flush()
			start = pos
			acc.refs = append(acc.refs[:0], entries...)
			if pos >= acc.hintReach && !slices.ContainsFunc(entries, func(e kvblock.EntryRef) bool { return filter.Has(e.PodIdentifier) }) {
				return false
			}
		}
		end = pos + 1
		return found || pos < acc.hintReach
	})
	if err == nil {
		flush()
	}
	return err
}

func sameResidency(a, b []kvblock.EntryRef) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		x, y := &a[i], &b[i]
		if x.PodOrdinal != y.PodOrdinal || x.TierOrdinal != y.TierOrdinal ||
			x.GroupIdx != y.GroupIdx || x.Speculative != y.Speculative {
			return false
		}
	}
	return true
}

// Feed the existing scorer at each change of residency or hint coverage.
func matchResidency(ctx context.Context, n int, observed []podResidency,
	acc *prefixAccumulator, prefixes map[string]int,
) (map[string]PodMatch, error) {
	// Bind ordinals once, including for readers with no private entries.
	active := make([]*tierRuns, 0, len(acc.filter)*2)
	for pod := range acc.filter {
		ordinal, ok := acc.pods[pod]
		if !ok {
			continue
		}
		p := &observed[ordinal]
		for i := range p.tiers {
			t := &p.tiers[i]
			t.ref.PodOrdinal = ordinal
			t.ref.TierOrdinal = acc.tierOrdinal(t.ref.DeviceTier)
			active = append(active, t)
		}
	}
	next := 0
	for pos := 0; pos < n; pos++ {
		if pos&matchCancellationMask == 0 && ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if pos < next && !acc.hintEnds() {
			acc.repeat()
			continue
		}
		next = n
		acc.refs = acc.refs[:0]
		for _, t := range active {
			if !t.seek(pos) {
				continue
			}
			if limit := observed[t.ref.PodOrdinal].loadEnd; limit > 0 && !t.ref.Speculative {
				if pos >= limit {
					continue
				}
				next = min(next, limit)
			}
			if t.first.start > pos {
				next = min(next, t.first.start)
				continue
			}
			next = min(next, t.first.end)
			acc.refs = append(acc.refs, t.ref)
		}
		if !acc.key(acc.refs) {
			break
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return acc.result(prefixes), nil
}
