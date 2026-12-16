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
	"errors"

	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

type windowMatcher struct {
	index  kvblock.KeyWalker
	layout func(string, int) ([]int, int)
	groups int
	draft  int
}

// SetWindowIndex enables GPU prefix and CPU offload matching before serving.
// layout returns the number of trailing blocks each group requires, or zero
// for groups that require the entire prefix, and the draft history in tokens.
func (k *Indexer) SetWindowIndex(index kvblock.Index, layout func(string, int) ([]int, int), groups int) error {
	walker, ok := index.(kvblock.KeyWalker)
	if !ok || k.keyWalker == nil || layout == nil || groups < 2 {
		return errors.New("window matching requires two walkable indexes and a hybrid group layout")
	}
	if len(k.tierScoring.tailOnly) > 0 {
		return errors.New("window matching does not support tailOnly tiers")
	}
	k.windows = &windowMatcher{index: walker, layout: layout, groups: groups, draft: -1}
	return nil
}

// SetDraftWindowGroup identifies a DFlash or DSpark group from the
// engine's cache plan. Its events have the same kind as target windows.
func (k *Indexer) SetDraftWindowGroup(group int) error {
	if k.windows == nil || group < 0 || group >= k.windows.groups {
		return errors.New("draftWindowGroup must identify a group in the configured window index")
	}
	k.windows.draft = group
	return nil
}

type windowPod struct {
	layout     []int
	draftStart int
	full       int
	gpu, cpu   windowTier
	matched    int
}

type windowTail struct{ last, run int }

type windowTier struct {
	count int
	dense []bool
	run   int
	hit   int
	tails []windowTail
}

// advance tracks consecutive full blocks and each window group's run length. A hole in a window expires when it falls outside the tail.
func (t *windowTier) advance(end int, layout []int, draft, draftStart int) int {
	if t.dense[end-1] {
		t.run++
	} else {
		t.run = 0
	}
	available := t.run
	for g, need := range layout {
		if need == 0 {
			continue
		}
		tail := &t.tails[g]
		if tail.last == end {
			tail.run++
		} else {
			tail.run = 0
		}
		// Only the part of the draft window before this hit must be cached.
		if g == draft {
			need = max(0, end-draftStart)
		}
		if tail.run < need {
			available = min(available, tail.run)
		}
	}
	return available
}

func (p *windowPod) tier(e kvblock.EntryRef) *windowTier {
	if !e.HasGroup || e.Speculative || e.GroupIdx < 0 || int(e.GroupIdx) >= len(p.layout) {
		return nil
	}
	switch e.DeviceTier {
	case GPUTier:
		return &p.gpu
	case CPUTier:
		return &p.cpu
	default:
		return nil
	}
}

func (k *Indexer) matchWindows(ctx context.Context, keys []kvblock.BlockHash, filter sets.Set[string], promptTokens int) (map[string]PodMatch, error) {
	size := k.tokenProcessor.BlockSize()
	if promptTokens == 0 {
		promptTokens = len(keys) * size
	}
	pods := map[string]*windowPod{}
	// Walk independently. A window can be absent at the first key, and a
	// KeyWalker holds the current key's lock during its callback.
	n := 0
	err := k.keyWalker.WalkKeys(ctx, keys, func(pos int, found bool, entries []kvblock.EntryRef) bool {
		if !found {
			return false
		}
		for _, e := range entries {
			id := e.PodIdentifier
			p, seen := pods[id]
			if pos == 0 && !seen && (len(filter) == 0 || filter.Has(id)) {
				layout, draftHistory := k.windows.layout(id, k.windows.draft)
				if len(layout) != k.windows.groups {
					continue
				}
				p = &windowPod{layout: layout, draftStart: max(0, promptTokens-draftHistory) / size}
				for _, v := range layout {
					if v == 0 {
						p.full++
					}
				}
				if p.full == 0 || p.full == len(layout) || (k.windows.draft >= 0 && layout[k.windows.draft] <= 1) {
					continue
				}
				p.gpu.tails = make([]windowTail, len(layout))
				p.cpu.tails = make([]windowTail, len(layout))
				pods[id] = p
			}
			if p != nil {
				if tier := p.tier(e); tier != nil && p.layout[e.GroupIdx] == 0 {
					tier.count++
				}
			}
		}
		anyFull := false
		for _, p := range pods {
			for _, tier := range []*windowTier{&p.gpu, &p.cpu} {
				ok := tier.count == p.full
				tier.dense = append(tier.dense, ok)
				tier.count = 0
				anyFull = anyFull || ok
			}
		}
		if anyFull {
			n++
		}
		return anyFull
	})
	if err != nil {
		return nil, err
	}
	err = k.windows.index.WalkKeys(ctx, keys[:n], func(pos int, _ bool, entries []kvblock.EntryRef) bool {
		end := pos + 1
		for _, e := range entries {
			if p := pods[e.PodIdentifier]; p != nil {
				if tier := p.tier(e); tier != nil {
					tier.tails[e.GroupIdx].last = end
				}
			}
		}
		for _, p := range pods {
			gpu := p.gpu.advance(end, p.layout, k.windows.draft, p.draftStart)
			cpu := p.cpu.advance(end, p.layout, k.windows.draft, p.draftStart)
			if gpu == end {
				p.gpu.hit = end
			}
			if cpu == end {
				p.cpu.hit = end
			}
			// Offload lookup starts at the last usable GPU checkpoint.
			if cpu >= end-p.gpu.hit {
				p.matched = end
			}
		}
		return true
	})
	if err != nil {
		return nil, err
	}
	out := make(map[string]PodMatch, len(pods))
	for id, p := range pods {
		gpu, total := p.gpu.hit, p.matched
		if total == 0 {
			continue
		}
		tiers := map[string]int{}
		if gpu > 0 {
			tiers[GPUTier] = gpu
		}
		if p.cpu.hit > 0 {
			tiers[CPUTier] = p.cpu.hit
		}
		score := float64(gpu)*k.tierScoring.weights[GPUTier] + float64(total-gpu)*k.tierScoring.weights[CPUTier]
		out[id] = PodMatch{MatchedBlocks: total, ConfirmedBlocks: total, WeightedScore: score, BlocksByTier: tiers}
	}
	return out, nil
}
