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

package kvcache_test

import (
	"fmt"
	"os"
	"runtime"
	"testing"
	"unsafe"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

const fullIndexBatch = 64

// fullIndexFixture populates numKeys request keys, each held by numPods pods
// on each of numTiers tiers, behind the production decorator chain. The
// returned keys are the block keys of one 240K-token prompt and all reside in
// the index.
func fullIndexFixture(b *testing.B, numKeys, numPods, numTiers int) (kvblock.Index, []kvblock.BlockHash) {
	b.Helper()
	if numKeys < benchKeys {
		b.Fatalf("index has %d keys, need at least %d for the match input", numKeys, benchKeys)
	}
	tiers := []string{"gpu", "cpu", "disk"}
	if numTiers > len(tiers) {
		b.Fatalf("fixture has %d tiers, max %d", numTiers, len(tiers))
	}

	podCacheSize := max(128, numPods*numTiers)
	inner, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{
		Size:         numKeys * 2,
		PodCacheSize: podCacheSize,
	})
	if err != nil {
		b.Fatal(err)
	}

	keys := make([]kvblock.BlockHash, numKeys)
	for i := range keys {
		keys[i] = kvblock.BlockHash(uint64(i) + 1)
	}
	entries := make([]kvblock.PodEntry, 0, numPods*numTiers)
	for t := 0; t < numTiers; t++ {
		for p := 0; p < numPods; p++ {
			entries = append(entries, kvblock.PodEntry{
				PodIdentifier: fmt.Sprintf("10.0.%d.%d:8000", p/256, p%256),
				DeviceTier:    tiers[t],
			})
		}
	}

	ctx := benchContext()
	for start := 0; start < numKeys; start += fullIndexBatch {
		end := min(start+fullIndexBatch, numKeys)
		if err := inner.Add(ctx, nil, keys[start:end], entries); err != nil {
			b.Fatal(err)
		}
	}
	if got := inner.Stats().TruncatedEntries; got != 0 {
		b.Fatalf("pod cap dropped %d entries; PodCacheSize must be at least %d", got, numPods*numTiers)
	}

	return kvblock.NewTracedIndex(kvblock.NewInstrumentedIndex(inner)), keys[:benchKeys]
}

// runFullIndexMatch measures a 3,750-block match against a populated index.
func runFullIndexMatch(b *testing.B, numKeys, numPods, numTiers int) {
	idx, keys := fullIndexFixture(b, numKeys, numPods, numTiers)
	indexer := benchMatcher(b, idx)
	ctx := benchContext()

	runtime.GC()
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	entriesPerKey := numPods * numTiers
	heapBytesPerKey := float64(ms.HeapAlloc) / float64(numKeys)

	matches, err := indexer.MatchBlockKeys(ctx, keys, nil)
	if err != nil {
		b.Fatal(err)
	}
	requireMatches(b, matches, numPods)

	b.ReportAllocs()
	b.ResetTimer()
	b.ReportMetric(float64(ms.HeapAlloc)/(1<<20), "heap-MB")
	b.ReportMetric(heapBytesPerKey, "heap-B/key")
	b.ReportMetric(heapBytesPerKey/float64(entriesPerKey), "heap-B/entry")
	b.ReportMetric(float64(unsafe.Sizeof(kvblock.EntryRef{})), "payload-B/entry")
	for i := 0; i < b.N; i++ {
		matches, err := indexer.MatchBlockKeys(ctx, keys, nil)
		if err != nil {
			b.Fatal(err)
		}
		requireMatches(b, matches, numPods)
	}
}

// BenchmarkMatchBlockKeysFullIndex measures a 3,750-block match against a
// fully populated index. The index sizes and per-key pod counts are the
// operating points used to compare the EntryRef representations.
//
// Run with -benchtime=Nx. Setup is part of each benchmark invocation, so
// duration-based calibration would repopulate the index repeatedly.
func BenchmarkMatchBlockKeysFullIndex(b *testing.B) {
	if !scaleBenchEnabled() {
		b.Skip("set KVINDEXER_SCALE_BENCH=1 to run")
	}
	for _, numKeys := range []int{1 << 20, 10 << 20} {
		for _, numPods := range []int{1, 5, 100} {
			b.Run(fmt.Sprintf("keys=%dM/pods=%d", numKeys>>20, numPods), func(b *testing.B) {
				if numKeys == 10<<20 && numPods == 100 && os.Getenv("KVINDEXER_FULL_INDEX_10M_100") != "1" {
					b.Skip("set KVINDEXER_FULL_INDEX_10M_100=1 to run the 10M x 100 case")
				}
				runFullIndexMatch(b, numKeys, numPods, 1)
			})
		}
	}
}

// BenchmarkMatchBlockKeysFullIndexMultiTier measures the same match when
// every block sits on 100 pods across gpu, cpu, and disk: 300 entries per
// key. Entries per key, not pods alone, set the per-key memory.
func BenchmarkMatchBlockKeysFullIndexMultiTier(b *testing.B) {
	if !scaleBenchEnabled() {
		b.Skip("set KVINDEXER_SCALE_BENCH=1 to run")
	}
	const numKeys = 1 << 20
	b.Run("keys=1M/pods=100/tiers=3", func(b *testing.B) {
		runFullIndexMatch(b, numKeys, 100, 3)
	})
}
