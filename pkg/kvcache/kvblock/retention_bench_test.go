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
	"os"
	"sync/atomic"
	"testing"

	"github.com/go-logr/logr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock/workload"
)

// runScaleBench reports whether the setup-heavy benchmarks should run.
func runScaleBench() bool {
	return os.Getenv("KVINDEXER_SCALE_BENCH") == "1"
}

// benchContext carries a discarding logger so controller-runtime's logger
// promise allocations do not count as index work.
func benchContext() context.Context {
	return log.IntoContext(context.Background(), logr.Discard())
}

// BenchmarkInMemoryIndexAddNewNames measures the write path when every Add
// batch carries names the index has not interned yet. The fresh=pod row
// assigns one pod identifier per batch and keeps the tier fixed; the
// fresh=pod+tier row also assigns a tier per batch.
//
// Run with a fixed iteration count below the 4096-tier cap, for example
// -benchtime=2000x: each iteration consumes interner slots and grows the
// index, and a new tier past the cap fails the Add. Runs only under
// KVINDEXER_SCALE_BENCH=1.
func BenchmarkInMemoryIndexAddNewNames(b *testing.B) {
	if !runScaleBench() {
		b.Skip("set KVINDEXER_SCALE_BENCH=1 to run the operating-point benches")
	}
	const batchSize = 64
	for _, freshTier := range []bool{false, true} {
		name := "fresh=pod"
		if freshTier {
			name = "fresh=pod+tier"
		}
		b.Run(name, func(b *testing.B) {
			idx, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{
				Size:         1 << 22,
				PodCacheSize: 8,
			})
			if err != nil {
				b.Fatal(err)
			}
			keys := make([]kvblock.BlockHash, batchSize)
			ctx := benchContext()
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				tier := "gpu"
				if freshTier {
					tier = fmt.Sprintf("tier-%d", i)
				}
				entries := []kvblock.PodEntry{{
					PodIdentifier: workload.PodName(i),
					DeviceTier:    tier,
				}}
				base := uint64(i)*batchSize + 1
				for j := range keys {
					keys[j] = kvblock.BlockHash(base + uint64(j))
				}
				if err := idx.Add(ctx, nil, keys, entries); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkInMemoryIndexAddWriterNames measures concurrent Add calls that
// each intern a distinct pod identifier, the worst case for the interner
// lock. Writers cycle through the configured tiers. It needs a fixed
// iteration count, for example -benchtime=2000x, so the total distinct names
// stay under the interner cap. Runs only under KVINDEXER_SCALE_BENCH=1.
func BenchmarkInMemoryIndexAddWriterNames(b *testing.B) {
	if !runScaleBench() {
		b.Skip("set KVINDEXER_SCALE_BENCH=1 to run the operating-point benches")
	}
	idx, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{
		Size:         1 << 22,
		PodCacheSize: 8,
	})
	if err != nil {
		b.Fatal(err)
	}
	const batchSize = 64
	tiers := []string{"gpu", "cpu", "disk"}
	var seq atomic.Uint64
	ctx := benchContext()
	b.ReportAllocs()
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		keys := make([]kvblock.BlockHash, batchSize)
		for pb.Next() {
			id := seq.Add(1)
			entries := []kvblock.PodEntry{{
				PodIdentifier: workload.PodName(int(id)), //#nosec G115 -- fixed iteration counts bound id
				DeviceTier:    tiers[id%uint64(len(tiers))],
			}}
			base := id*batchSize + 1
			for j := range keys {
				keys[j] = kvblock.BlockHash(base + uint64(j))
			}
			if err := idx.Add(ctx, nil, keys, entries); err != nil {
				b.Error(err)
				return
			}
		}
	})
}

// BenchmarkEvictAtScale measures Evict over a hot prefix on a million-key
// index. The prefix is re-added outside the timed region, so every iteration
// removes the same entries from a fully populated store. The multi-tier row
// removes 96 records per key; the pod rows remove 8 and 96. Runs only under
// KVINDEXER_SCALE_BENCH=1.
func BenchmarkEvictAtScale(b *testing.B) {
	if !runScaleBench() {
		b.Skip("set KVINDEXER_SCALE_BENCH=1 to run the operating-point benches")
	}
	const (
		numKeys   = 1 << 20
		hotKeys   = 3750
		bgPod     = "10.255.255.255:9000"
		batchSize = 64
	)
	hot := make([]kvblock.BlockHash, hotKeys)
	for i := range hot {
		hot[i] = kvblock.BlockHash(uint64(i) + 1)
	}
	ctx := benchContext()

	for _, tc := range []struct {
		name    string
		entries []kvblock.PodEntry
	}{
		{name: "pods=8", entries: tierEntries(8, 1)},
		{name: "pods=96", entries: tierEntries(96, 1)},
		{name: "pods=32/tiers=3", entries: tierEntries(32, 3)},
	} {
		b.Run(tc.name, func(b *testing.B) {
			idx, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{
				Size:         numKeys * 2,
				PodCacheSize: 128,
			})
			if err != nil {
				b.Fatal(err)
			}
			bg := []kvblock.PodEntry{{PodIdentifier: bgPod, DeviceTier: "gpu"}}
			keys := make([]kvblock.BlockHash, batchSize)
			for base := uint64(1); base <= numKeys; base += batchSize {
				for j := range keys {
					keys[j] = kvblock.BlockHash(base + uint64(j))
				}
				if err := idx.Add(ctx, nil, keys, bg); err != nil {
					b.Fatal(err)
				}
			}
			if err := idx.Add(ctx, nil, hot, tc.entries); err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := idx.Evict(ctx, kvblock.RequestKey, hot, tc.entries); err != nil {
					b.Fatal(err)
				}
				b.StopTimer()
				if err := idx.Add(ctx, nil, hot, tc.entries); err != nil {
					b.Fatal(err)
				}
				b.StartTimer()
			}
		})
	}
}

// tierEntries returns numPods pods on each of numTiers tiers, so the entry
// slice holds numPods*numTiers distinct entries per key.
func tierEntries(numPods, numTiers int) []kvblock.PodEntry {
	tiers := []string{"gpu", "cpu", "disk"}
	entries := make([]kvblock.PodEntry, 0, numPods*numTiers)
	for t := 0; t < numTiers; t++ {
		for p := 0; p < numPods; p++ {
			entries = append(entries, kvblock.PodEntry{
				PodIdentifier: workload.PodName(p),
				DeviceTier:    tiers[t],
			})
		}
	}
	return entries
}

// BenchmarkInMemoryIndexNameRetention reports live heap retained by a
// long-lived index after churn cycles that intern a fresh pod name and
// release every entry. Each cycle adds one batch, evicts half of it, and
// clears the pod, so resident entries return to zero while the names stay.
// The reported bytes cover the index's fixed overhead plus retained names;
// compare the per-cycle figure across cycle counts for the growth slope.
//
// The benchmark runs one scenario per iteration, so use -benchtime=1x with
// -count for samples. Runs only under KVINDEXER_SCALE_BENCH=1.
func BenchmarkInMemoryIndexNameRetention(b *testing.B) {
	if !runScaleBench() {
		b.Skip("set KVINDEXER_SCALE_BENCH=1 to run the operating-point benches")
	}
	const churnKeys = 64
	keys := make([]kvblock.BlockHash, churnKeys)
	for i := range keys {
		keys[i] = kvblock.BlockHash(uint64(i) + 1)
	}
	ctx := benchContext()
	// 1 << 20 is the pod interner cap; the last row measures retained heap
	// at the plateau.
	for _, cycles := range []int{1000, 10000, 100000, 1 << 20} {
		b.Run(fmt.Sprintf("cycles=%d", cycles), func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				before := workload.ReadHeap()
				idx, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{
					Size:         1 << 16,
					PodCacheSize: 8,
				})
				if err != nil {
					b.Fatal(err)
				}
				for c := 0; c < cycles; c++ {
					entries := []kvblock.PodEntry{{
						PodIdentifier: workload.PodName(c),
						DeviceTier:    "gpu",
					}}
					if err := idx.Add(ctx, nil, keys, entries); err != nil {
						b.Fatal(err)
					}
					if err := idx.Evict(ctx, kvblock.RequestKey, keys[:churnKeys/2], entries); err != nil {
						b.Fatal(err)
					}
					if err := idx.Clear(ctx, entries[0].PodIdentifier); err != nil {
						b.Fatal(err)
					}
				}
				after := workload.ReadHeap()
				stats := idx.Stats()
				if stats.ResidentKeys != 0 {
					b.Fatalf("resident keys after churn %d, want 0", stats.ResidentKeys)
				}
				bytes := workload.Delta(after.HeapAlloc, before.HeapAlloc)
				b.ReportMetric(float64(bytes)/float64(cycles), "retained-B/cycle")
				b.ReportMetric(float64(bytes)/(1<<20), "retained-MB")
				b.ReportMetric(float64(stats.ResidentKeys), "resident-keys")
			}
		})
	}
}
