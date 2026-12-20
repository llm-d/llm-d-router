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

package kvblock_test

import (
	"context"
	"fmt"
	"math/rand"
	"testing"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock/workload"
)

const (
	replaySize         = 8192
	replayPrefixKeys   = 64
	replayChurnKeys    = 32
	replaySteps        = 20000
	replayZipfExponent = 1.1
)

// replayResult counts the keys each kind of lookup asked for and found.
type replayResult struct {
	hotAsked, hotFound     int
	churnAsked, churnFound int
}

// replayEviction runs one deterministic trace against an index of
// replaySize keys and returns what the lookups found.
// Each step reads one shared prefix chosen by a Zipf draw and re-adds the
// part it missed, as an engine republishes the blocks it recomputed.
// Each step also starts a conversation that adds its own keys and reads
// them once on its second turn, so the index always holds keys read only
// once that compete with the shared prefixes for space.
func replayEviction(tb testing.TB, hotPrefixes int) replayResult {
	tb.Helper()
	ctx := context.Background()
	idx, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{Size: replaySize, PodCacheSize: 4})
	if err != nil {
		tb.Fatal(err)
	}
	entries := []kvblock.PodEntry{{PodIdentifier: workload.PodName(0), DeviceTier: "gpu"}}
	keysOf := func(space, id uint64, n int) []kvblock.BlockHash {
		keys := make([]kvblock.BlockHash, n)
		for i := range keys {
			keys[i] = kvblock.BlockHash(space<<40 | id<<20 | uint64(i+1)) //#nosec G115 -- test data, small indexes
		}
		return keys
	}
	add := func(keys []kvblock.BlockHash) {
		if err := idx.Add(ctx, nil, keys, entries); err != nil {
			tb.Fatal(err)
		}
	}
	lookup := func(keys []kvblock.BlockHash) int {
		found, err := idx.Lookup(ctx, keys, nil)
		if err != nil {
			tb.Fatal(err)
		}
		return len(found)
	}

	prefixes := make([][]kvblock.BlockHash, hotPrefixes)
	for p := range prefixes {
		prefixes[p] = keysOf(1, uint64(p), replayPrefixKeys) //#nosec G115 -- small loop index
		add(prefixes[p])
	}
	rng := rand.New(rand.NewSource(1))                                      //#nosec G404 -- a fixed seed makes both stores replay the same trace
	zipf := rand.NewZipf(rng, replayZipfExponent, 1, uint64(hotPrefixes-1)) //#nosec G115 -- small count

	var res replayResult
	var pending []kvblock.BlockHash
	for step := range replaySteps {
		hot := prefixes[zipf.Uint64()]
		n := lookup(hot)
		res.hotAsked += len(hot)
		res.hotFound += n
		if n < len(hot) {
			add(hot[n:])
		}
		if pending != nil {
			res.churnAsked += len(pending)
			res.churnFound += lookup(pending)
		}
		pending = keysOf(2, uint64(step), replayChurnKeys) //#nosec G115 -- small loop index
		add(pending)
	}
	return res
}

// BenchmarkInMemoryIndexEvictionReplay compares which keys the store keeps
// when the index is full, by replaying one fixed trace of shared prefixes and
// one-time conversations.
// hot-hit-ratio is the share of shared-prefix keys a lookup found, and
// churn-hit-ratio the share of a conversation's keys its second turn found.
// The trace is deterministic, so one iteration gives the result and timing is
// not the point.
// Run the same benchmark on the parent commit for the exact-LRU control:
//
//	go test -run='^$' -bench=EvictionReplay -benchtime=1x ./pkg/kvcache/kvblock/
func BenchmarkInMemoryIndexEvictionReplay(b *testing.B) {
	for _, hotPrefixes := range []int{32, 64, 96, 112} {
		hotKeys := hotPrefixes * replayPrefixKeys
		b.Run(fmt.Sprintf("hot=%d%%", hotKeys*100/replaySize), func(b *testing.B) {
			var res replayResult
			for range b.N {
				res = replayEviction(b, hotPrefixes)
			}
			b.ReportMetric(float64(res.hotFound)/float64(res.hotAsked), "hot-hit-ratio")
			b.ReportMetric(float64(res.churnFound)/float64(res.churnAsked), "churn-hit-ratio")
		})
	}
}
