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

type residency struct {
	runs       map[kvblock.PodEntry][]blockRun
	privateEnd map[string]int
	loadEnd    map[string]int
}

func (r residency) add(start, end int, entry kvblock.PodEntry) {
	// Single-group events may omit group zero. Keep other groups distinct.
	if entry.GroupIdx == 0 {
		entry.HasGroup = false
	}
	// Both index readers visit runs in prompt order. A private prefix can
	// cross tiers, but a speculative block cannot close a gap.
	if pod := entry.PodIdentifier; !entry.Speculative && start <= r.privateEnd[pod] {
		r.privateEnd[pod] = max(r.privateEnd[pod], end)
	}
	runs := r.runs[entry]
	if n := len(runs); n > 0 && runs[n-1].end >= start {
		runs[n-1].end = end
		return
	}
	r.runs[entry] = append(runs, blockRun{start, end})
}

// A chunk that overlaps the GPU prefix still needs every block, including
// the ones the GPU holds. A gap before that chunk does not prevent a load.
func (reader SharedCPUReader) loadEnd(gpu int, runs []blockRun) int {
	chunk := reader.BlocksPerChunk
	start := gpu - gpu%chunk
	for _, run := range runs {
		if run.start > start {
			break
		}
		end := run.end - run.end%chunk
		if end-gpu >= reader.MinLoadBlocks {
			return end
		}
	}
	return gpu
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
	// Delay scoring until the last block of each retrieval unit is known.
	// Keep one copy of each pool run regardless of its reader count.
	observed := residency{
		runs:       make(map[kvblock.PodEntry][]blockRun),
		privateEnd: make(map[string]int),
		loadEnd:    make(map[string]int),
	}
	if err := k.readResidency(ctx, keys, filter, observed, hints); err != nil {
		return nil, err
	}
	prefixes := map[string]int{}
	for pod, reader := range readers {
		if !reader.eligible(pod, candidates) {
			continue
		}
		if prefix := observed.bindReader(pod, reader, servable); prefix > 0 {
			prefixes[pod] = prefix
		}
	}
	return observed.match(ctx, servable, k.tierScoring, candidates, hints, prefixes)
}

// bindReader projects a legal CPU suffix onto the reader. The tier prefix
// starts at zero and can overlap GPU hits or be empty for a suffix-only load.
func (r residency) bindReader(pod string, reader SharedCPUReader, servable int) int {
	pool := r.runs[kvblock.PodEntry{PodIdentifier: reader.Pool, DeviceTier: NodeCPUTier}]
	if len(pool) == 0 {
		return 0
	}
	gpuEntry := kvblock.PodEntry{PodIdentifier: pod, DeviceTier: GPUTier}
	runs := r.runs[gpuEntry]
	gpu := 0
	if len(runs) > 0 && runs[0].start == 0 {
		gpu = runs[0].end
	}

	// A final block can complete a retrieval unit even when it cannot score.
	end := reader.loadEnd(gpu, pool)
	// Keep private scoring on a tie. Compare the two independently usable
	// prefixes before allowing a pool hit to displace private GPU runs.
	if min(end, servable) > r.privateEnd[pod] {
		r.loadEnd[pod] = end
		// A CPU load cannot resume a GPU prefix past its first miss.
		if gpu > 0 {
			r.runs[gpuEntry] = runs[:1]
		} else {
			delete(r.runs, gpuEntry)
		}
		r.runs[kvblock.PodEntry{PodIdentifier: pod, DeviceTier: NodeCPUTier}] = []blockRun{{gpu, end}}
	}
	return min(servable, reader.loadEnd(0, pool), end-end%reader.BlocksPerChunk)
}

func (k *Indexer) readResidency(ctx context.Context, keys []kvblock.BlockHash,
	filter sets.Set[string], observed residency, hints map[string]int,
) error {
	if k.keyWalker != nil {
		reach := 0
		for _, n := range hints {
			reach = max(reach, n)
		}
		return observed.walk(ctx, k.keyWalker, keys, filter, reach)
	}
	lookupFilter := filter
	if len(hints) > 0 {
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
				observed.add(pos, pos+1, entry)
			}
		}
	}
	return ctx.Err()
}

// Consecutive keys often have identical entries. Copy the borrowed entries
// once per run so the filter and residency maps are consulted once per run.
func (r residency) walk(ctx context.Context, walker kvblock.KeyWalker, keys []kvblock.BlockHash,
	filter sets.Set[string], hintReach int,
) error {
	var previous []kvblock.EntryRef
	start, end := 0, 0
	flush := func() {
		for _, ref := range previous {
			if filter.Has(ref.PodIdentifier) {
				r.add(start, end, ref.PodEntry)
			}
		}
	}
	err := walker.WalkKeys(ctx, keys, func(pos int, found bool, entries []kvblock.EntryRef) bool {
		if !sameResidency(previous, entries) {
			flush()
			start = pos
			previous = append(previous[:0], entries...)
			if pos >= hintReach && !slices.ContainsFunc(entries, func(e kvblock.EntryRef) bool { return filter.Has(e.PodIdentifier) }) {
				return false
			}
		}
		end = pos + 1
		return found || pos < hintReach
	})
	if err != nil {
		return err
	}
	flush()
	return nil
}

func sameResidency(a, b []kvblock.EntryRef) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if sigOf(&a[i]) != sigOf(&b[i]) || a[i].GroupIdx != b[i].GroupIdx {
			return false
		}
	}
	return true
}

// Feed the existing scorer at each change of residency or hint coverage.
func (r residency) match(ctx context.Context, n int, ts tierScoring,
	candidates sets.Set[string], hints, prefixes map[string]int,
) (map[string]PodMatch, error) {
	acc := acquireAccumulator(ts, candidates, hints)
	defer releaseAccumulator(acc)
	var refs []kvblock.EntryRef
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
		refs = refs[:0]
		for entry, runs := range r.runs {
			if !candidates.Has(entry.PodIdentifier) {
				continue
			}
			// A shared load cannot make a later private suffix reachable.
			if limit := r.loadEnd[entry.PodIdentifier]; limit > 0 && !entry.Speculative {
				if pos >= limit {
					continue
				}
				next = min(next, limit)
			}
			if runs[0].end <= pos {
				runs = runs[1:]
				if len(runs) == 0 {
					delete(r.runs, entry)
					continue
				}
				r.runs[entry] = runs
			}
			if runs[0].start > pos {
				next = min(next, runs[0].start)
				continue
			}
			next = min(next, runs[0].end)
			refs = append(refs, kvblock.EntryRef{
				PodEntry:    entry,
				PodOrdinal:  acc.podOrdinal(entry.PodIdentifier),
				TierOrdinal: acc.tierOrdinal(entry.DeviceTier),
			})
		}
		if !acc.key(refs) {
			break
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return acc.result(prefixes), nil
}
