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
	"runtime"
	"sync"
	"sync/atomic"
	"testing"

	uberzap "go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"k8s.io/apimachinery/pkg/util/sets"
	"sigs.k8s.io/controller-runtime/pkg/log"
	crzap "sigs.k8s.io/controller-runtime/pkg/log/zap"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock/workload"
)

// populateIndex fills an in-memory index with numKeys request keys, each held
// by numPods pods on the gpu tier. Returns the index and the ordered keys.
func populateIndex(b *testing.B, numKeys, numPods int) (*kvblock.InMemoryIndex, []kvblock.BlockHash) {
	b.Helper()
	idx, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{
		Size:         1 << 20,
		PodCacheSize: 128,
	})
	if err != nil {
		b.Fatal(err)
	}
	keys := make([]kvblock.BlockHash, numKeys)
	for i := range keys {
		keys[i] = kvblock.BlockHash(uint64(i) + 1)
	}
	entries := make([]kvblock.PodEntry, numPods)
	for p := range entries {
		entries[p] = kvblock.PodEntry{
			PodIdentifier: fmt.Sprintf("10.0.%d.%d:8000", p/256, p%256),
			DeviceTier:    "gpu",
		}
	}
	if err := idx.Add(context.Background(), nil, keys, entries); err != nil {
		b.Fatal(err)
	}
	return idx, keys
}

// BenchmarkInMemoryIndexLookup measures a full-hit lookup of the block keys a
// 240K-token prompt produces at block size 64 (3750 keys), across fleet sizes.
func BenchmarkInMemoryIndexLookup(b *testing.B) {
	const numKeys = 3750
	for _, numPods := range []int{8, 96} {
		for _, filtered := range []bool{false, true} {
			name := fmt.Sprintf("keys=3750/pods=%d/filtered=%v", numPods, filtered)
			b.Run(name, func(b *testing.B) {
				idx, keys := populateIndex(b, numKeys, numPods)
				podSet := sets.New[string]()
				if filtered {
					for p := 0; p < numPods/2; p++ {
						podSet.Insert(fmt.Sprintf("10.0.%d.%d:8000", p/256, p%256))
					}
				}
				ctx := context.Background()
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					res, err := idx.Lookup(ctx, keys, podSet)
					if err != nil {
						b.Fatal(err)
					}
					if len(res) != numKeys {
						b.Fatalf("unexpected result size %d", len(res))
					}
				}
			})
		}
	}
}

// BenchmarkInMemoryIndexClearUnseenPod measures clearing a pod the index never
// held, as a subscriber does before it loads a pod's first snapshot.
func BenchmarkInMemoryIndexClearUnseenPod(b *testing.B) {
	idx, _ := populateIndex(b, 1<<20, 8)
	ctx := context.Background()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := idx.Clear(ctx, "10.1.0.1:8000"); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkInMemoryIndexAdd measures ingesting one BlockStored event's worth
// of keys (64 blocks) for a single pod entry, over a warm index.
func BenchmarkInMemoryIndexAdd(b *testing.B) {
	idx, _ := populateIndex(b, 1<<16, 4)
	entries := []kvblock.PodEntry{{PodIdentifier: "10.0.0.1:8000", DeviceTier: "gpu"}}
	engineKeys := make([]kvblock.BlockHash, 64)
	requestKeys := make([]kvblock.BlockHash, 64)
	ctx := context.Background()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		base := uint64(i)*64 + 1
		for j := range engineKeys {
			engineKeys[j] = kvblock.BlockHash(base + uint64(j))
			requestKeys[j] = kvblock.BlockHash(base + uint64(j))
		}
		if err := idx.Add(ctx, engineKeys, requestKeys, entries); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkInMemoryIndexAddRefresh measures adding a pod entry to 64 keys that
// hold it already in a full pod cache. The newest entry stays where it is; any
// other one moves behind it, which copies the key's entries.
func BenchmarkInMemoryIndexAddRefresh(b *testing.B) {
	const holders = 10
	keys := make([]kvblock.BlockHash, 64)
	for i := range keys {
		keys[i] = kvblock.BlockHash(uint64(i) + 1)
	}
	pods := make([][]kvblock.PodEntry, holders)
	for i := range pods {
		pods[i] = []kvblock.PodEntry{{PodIdentifier: workload.PodName(i), DeviceTier: "gpu"}}
	}
	for _, tc := range []struct {
		name string
		pods [][]kvblock.PodEntry
	}{
		{name: "newest", pods: pods[holders-1:]},
		{name: "oldest", pods: pods},
	} {
		b.Run(tc.name, func(b *testing.B) {
			idx, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{Size: len(keys), PodCacheSize: holders})
			if err != nil {
				b.Fatal(err)
			}
			ctx := context.Background()
			for _, entries := range pods {
				if err := idx.Add(ctx, nil, keys, entries); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := idx.Add(ctx, nil, keys, tc.pods[i%len(tc.pods)]); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkInMemoryIndexMixed measures lookup latency while concurrent
// writers ingest events, approximating the 96-rank firehose against
// per-request scoring reads.
func BenchmarkInMemoryIndexMixed(b *testing.B) {
	const numKeys = 3750
	idx, keys := populateIndex(b, numKeys, 16)
	ctx := context.Background()

	stop := make(chan struct{})
	var writers sync.WaitGroup
	defer func() {
		close(stop)
		writers.Wait()
	}()
	for w := 0; w < 4; w++ {
		writers.Add(1)
		go func(w int) {
			defer writers.Done()
			entries := []kvblock.PodEntry{{PodIdentifier: fmt.Sprintf("10.1.0.%d:8000", w), DeviceTier: "gpu"}}
			engineKeys := make([]kvblock.BlockHash, 64)
			requestKeys := make([]kvblock.BlockHash, 64)
			for i := uint64(0); ; i++ {
				select {
				case <-stop:
					return
				default:
				}
				base := (uint64(w)<<32 | i*64) + 1 //#nosec G115 -- test data, w is a small worker index
				for j := range engineKeys {
					engineKeys[j] = kvblock.BlockHash(base + uint64(j))
					requestKeys[j] = kvblock.BlockHash(base + uint64(j))
				}
				_ = idx.Add(ctx, engineKeys, requestKeys, entries)
			}
		}(w)
	}

	podSet := sets.New[string]()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := idx.Lookup(ctx, keys, podSet); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkInMemoryIndexWalkKeys measures the ordered walk over the same
// workload as BenchmarkInMemoryIndexLookup, touching every entry.
func BenchmarkInMemoryIndexWalkKeys(b *testing.B) {
	const numKeys = 3750
	for _, numPods := range []int{8, 96} {
		b.Run(fmt.Sprintf("keys=3750/pods=%d", numPods), func(b *testing.B) {
			idx, keys := populateIndex(b, numKeys, numPods)
			ctx := context.Background()
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				seen := 0
				err := idx.WalkKeys(ctx, keys, func(_ int, _ bool, entries []kvblock.EntryRef) bool {
					seen += len(entries)
					return true
				})
				if err != nil {
					b.Fatal(err)
				}
				if seen != numKeys*numPods {
					b.Fatalf("visited %d entries, want %d", seen, numKeys*numPods)
				}
			}
		})
	}
}

// populateEngineMappedKeys fills idx with numKeys 1:1 engine and request
// keys in Add batches, and returns every key in order.
func populateEngineMappedKeys(b *testing.B, idx *kvblock.InMemoryIndex, numKeys int) []kvblock.BlockHash {
	b.Helper()
	const batchSize = 64
	entries := []kvblock.PodEntry{{PodIdentifier: workload.PodName(0), DeviceTier: "gpu"}}
	keys := make([]kvblock.BlockHash, batchSize)
	ctx := context.Background()
	for base := uint64(1); base <= uint64(numKeys); base += batchSize {
		for j := range keys {
			keys[j] = kvblock.BlockHash(base + uint64(j))
		}
		if err := idx.Add(ctx, keys, keys, entries); err != nil {
			b.Fatal(err)
		}
	}
	allKeys := make([]kvblock.BlockHash, numKeys)
	for i := range allKeys {
		allKeys[i] = kvblock.BlockHash(uint64(i) + 1)
	}
	return allKeys
}

// BenchmarkInMemoryIndexGetRequestKey isolates the engine-key map's read
// path (parent-hash resolution) over a million 1:1 mappings.
func BenchmarkInMemoryIndexGetRequestKey(b *testing.B) {
	idx, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{Size: 1 << 21, PodCacheSize: 8})
	if err != nil {
		b.Fatal(err)
	}
	const numKeys = 1 << 20
	allKeys := populateEngineMappedKeys(b, idx, numKeys)
	ctx := context.Background()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := idx.GetRequestKey(ctx, allKeys[i%numKeys]); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkInMemoryIndexAddNoEngineKeys is BenchmarkInMemoryIndexAdd without
// the engine-key mapping writes, isolating the main store's write cost.
func BenchmarkInMemoryIndexAddNoEngineKeys(b *testing.B) {
	idx, _ := populateIndex(b, 1<<16, 4)
	entries := []kvblock.PodEntry{{PodIdentifier: "10.0.0.1:8000", DeviceTier: "gpu"}}
	requestKeys := make([]kvblock.BlockHash, 64)
	ctx := context.Background()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		base := uint64(i)*64 + 1
		for j := range requestKeys {
			requestKeys[j] = kvblock.BlockHash(base + uint64(j))
		}
		if err := idx.Add(ctx, nil, requestKeys, entries); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkInMemoryIndexGetRequestKeyContention measures parent-hash
// resolution (GetRequestKey) under concurrent writers, across read:write
// mixes with parallel readers. Readers take the engine-key LRU's internal
// lock, which Add's mapping writes also take inside its critical section,
// so the bench measures that lock under write pressure.
func BenchmarkInMemoryIndexGetRequestKeyContention(b *testing.B) {
	const numKeys = 1 << 20
	idx, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{Size: numKeys * 2, PodCacheSize: 8})
	if err != nil {
		b.Fatal(err)
	}
	allKeys := populateEngineMappedKeys(b, idx, numKeys)
	ctx := context.Background()

	for _, writers := range []int{0, 1, 4} {
		name := fmt.Sprintf("writers=%d", writers)
		if writers == 0 {
			name = "pure-read"
		}
		b.Run(name, func(b *testing.B) {
			stop := make(chan struct{})
			var wg sync.WaitGroup
			defer func() {
				close(stop)
				wg.Wait()
			}()
			for w := 0; w < writers; w++ {
				wg.Add(1)
				go func(w int) {
					defer wg.Done()
					writerEntries := []kvblock.PodEntry{{PodIdentifier: fmt.Sprintf("10.1.0.%d:8000", w), DeviceTier: "gpu"}}
					engineKeys := make([]kvblock.BlockHash, 64)
					requestKeys := make([]kvblock.BlockHash, 64)
					// One fixed range per writer, re-added: unbounded fresh
					// keys would reach the engine map's count cap and evict
					// the readers' mappings mid-bench. The re-add still pays
					// the full Add critical section the readers contend with.
					base := uint64(w)<<40 + 1 //#nosec G115 -- test data, w is a small worker index
					for j := range engineKeys {
						engineKeys[j] = kvblock.BlockHash(base + uint64(j))
						requestKeys[j] = kvblock.BlockHash(base + uint64(j))
					}
					for {
						select {
						case <-stop:
							return
						default:
						}
						_ = idx.Add(ctx, engineKeys, requestKeys, writerEntries)
					}
				}(w)
			}

			b.ReportAllocs()
			b.ResetTimer()
			b.RunParallel(func(pb *testing.PB) {
				n := 0
				for pb.Next() {
					if _, err := idx.GetRequestKey(ctx, allKeys[n%numKeys]); err != nil {
						b.Error(err)
						return
					}
					n++
				}
			})
		})
	}
}

// BenchmarkInMemoryResidencyAttribution reports the main-store and
// engine-map shares of steady-state residency: live heap after populating
// with engine mappings, minus the same population without them. Runs only
// under KVINDEXER_SCALE_BENCH=1.
func BenchmarkInMemoryResidencyAttribution(b *testing.B) {
	if os.Getenv("KVINDEXER_SCALE_BENCH") != "1" {
		b.Skip("set KVINDEXER_SCALE_BENCH=1 to run the operating-point benches")
	}
	const numKeys = 1 << 20
	entries := []kvblock.PodEntry{{PodIdentifier: "10.0.0.1:8000", DeviceTier: "gpu"}}
	const batchSize = 64

	for _, tc := range []struct {
		name       string
		engineKeys bool
		reportAs   string
	}{{
		name:       "with-engine-keys",
		engineKeys: true,
		reportAs:   "total-B/key",
	}, {
		name:       "request-keys-only",
		engineKeys: false,
		reportAs:   "mainstore-B/key",
	}} {
		b.Run(tc.name, func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				before := workload.ReadHeap()
				idx, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{Size: numKeys * 2, PodCacheSize: 8})
				if err != nil {
					b.Fatal(err)
				}
				ctx := context.Background()
				for base := uint64(1); base <= uint64(numKeys); base += batchSize {
					// The engine map stores subslices of keys, so each batch
					// needs its own backing array.
					keys := make([]kvblock.BlockHash, batchSize)
					for j := range keys {
						keys[j] = kvblock.BlockHash(base + uint64(j))
					}
					var eng []kvblock.BlockHash
					if tc.engineKeys {
						eng = keys
					}
					if err := idx.Add(ctx, eng, keys, entries); err != nil {
						b.Fatal(err)
					}
				}
				after := workload.ReadHeap()
				// Keep the index live across the snapshot's GC: without a later
				// use it is unreachable there and the collector frees it before
				// HeapAlloc is read.
				runtime.KeepAlive(idx)
				b.ReportMetric(float64(workload.Delta(after.HeapAlloc, before.HeapAlloc))/float64(numKeys), tc.reportAs)
			}
		})
	}
}

// evictCycleInputs returns one 16-block engine chain, the single pod entry that
// holds it, and a context whose logger sits at Info level. The index still
// derives a trace logger per call, and with V(TRACE) disabled the unguarded
// calls pay only to box their arguments.
func evictCycleInputs(tb testing.TB) (engineKeys, requestKeys []kvblock.BlockHash, entries []kvblock.PodEntry, ctx context.Context) {
	tb.Helper()
	const blocks = 16
	engineKeys = make([]kvblock.BlockHash, blocks)
	for i := range engineKeys {
		engineKeys[i] = kvblock.BlockHash(uint64(i) + 1)
	}
	requestKeys = []kvblock.BlockHash{kvblock.BlockHash(1) << 32}
	entries = []kvblock.PodEntry{{PodIdentifier: "10.0.0.1:8000", DeviceTier: "gpu"}}
	logger := crzap.New(crzap.Level(uberzap.NewAtomicLevelAt(zapcore.InfoLevel)))
	return engineKeys, requestKeys, entries, log.IntoContext(context.Background(), logger)
}

// BenchmarkInMemoryIndexEvictCycle measures one BlockRemoved-shaped cycle: add a
// 16-block engine chain, then evict it, with V(TRACE) disabled.
//
// Run:
//
//	go test -run='^$' -bench=EvictCycle -benchmem -count=10 ./pkg/kvcache/kvblock/ | tee bench.out
//	benchstat bench.out
func BenchmarkInMemoryIndexEvictCycle(b *testing.B) {
	idx, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{Size: 1 << 20, PodCacheSize: 128})
	if err != nil {
		b.Fatal(err)
	}
	engineKeys, requestKeys, entries, ctx := evictCycleInputs(b)
	b.ReportAllocs()
	for b.Loop() {
		if err := idx.Add(ctx, engineKeys, requestKeys, entries); err != nil {
			b.Fatal(err)
		}
		if err := idx.Evict(ctx, kvblock.EngineKey, engineKeys, entries); err != nil {
			b.Fatal(err)
		}
	}
}

// Shape of BenchmarkInMemoryIndexConcurrentRead.
// The fleet is 1,500 pods and each key is held by 8 of them.
// A prompt is 512 keys, 32K tokens at block size 64.
const (
	concurrentReadFleet      = 1500
	concurrentReadHolders    = 8
	concurrentReadPrompts    = 64
	concurrentReadPromptKeys = 512
	concurrentReadBatch      = 64
)

// populateConcurrentRead adds concurrentReadPrompts disjoint prompts to idx,
// each held by its own window of the fleet, and returns their keys.
func populateConcurrentRead(b *testing.B, idx *kvblock.InMemoryIndex) [][]kvblock.BlockHash {
	b.Helper()
	ctx := context.Background()
	prompts := make([][]kvblock.BlockHash, concurrentReadPrompts)
	for p := range prompts {
		entries := make([]kvblock.PodEntry, concurrentReadHolders)
		for h := range entries {
			pod := (p*concurrentReadHolders + h) % concurrentReadFleet
			entries[h] = kvblock.PodEntry{PodIdentifier: workload.PodName(pod), DeviceTier: "gpu"}
		}
		keys := make([]kvblock.BlockHash, concurrentReadPromptKeys)
		for i := range keys {
			keys[i] = kvblock.BlockHash(uint64(p)<<32 | uint64(i+1)) //#nosec G115 -- test data, small indexes
		}
		for start := 0; start < len(keys); start += concurrentReadBatch {
			batch := keys[start : start+concurrentReadBatch]
			if err := idx.Add(ctx, nil, batch, entries); err != nil {
				b.Fatal(err)
			}
		}
		prompts[p] = keys
	}
	return prompts
}

// BenchmarkInMemoryIndexConcurrentRead measures read throughput as more
// scorers read at once, for Lookup and WalkKeys, with and without writers.
// The writers add and evict their own keys, so the readers' keys stay in
// the index and every run reads the same amount.
// A read marks the keys it visited under the store's shared lock, so readers
// contend only with the writers' exclusive acquisitions.
// keys-found/op checks that every read found its whole prompt.
//
// Run:
//
//	go test -run='^$' -bench=ConcurrentRead -benchmem -count=10 ./pkg/kvcache/kvblock/ | tee bench.out
//	benchstat bench.out
func BenchmarkInMemoryIndexConcurrentRead(b *testing.B) {
	type readFunc func(ctx context.Context, idx *kvblock.InMemoryIndex, keys []kvblock.BlockHash) (int, error)
	reads := []struct {
		name string
		read readFunc
	}{
		{"lookup", func(ctx context.Context, idx *kvblock.InMemoryIndex, keys []kvblock.BlockHash) (int, error) {
			res, err := idx.Lookup(ctx, keys, nil)
			return len(res), err
		}},
		{"walk", func(ctx context.Context, idx *kvblock.InMemoryIndex, keys []kvblock.BlockHash) (int, error) {
			found := 0
			err := idx.WalkKeys(ctx, keys, func(_ int, ok bool, _ []kvblock.EntryRef) bool {
				if ok {
					found++
				}
				return true
			})
			return found, err
		}},
	}
	readKeys := concurrentReadPrompts * concurrentReadPromptKeys
	for _, writers := range []int{0, 4} {
		for _, r := range reads {
			for _, readers := range []int{1, 2, 4, 8, 16, 32, 64} {
				name := fmt.Sprintf("%s/writers=%d/readers=%d", r.name, writers, readers)
				b.Run(name, func(b *testing.B) {
					// Room for the prompts and every writer's batch, so no
					// capacity eviction reaches the readers' keys.
					idx, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{
						Size:         readKeys + writers*concurrentReadBatch,
						PodCacheSize: concurrentReadHolders,
					})
					if err != nil {
						b.Fatal(err)
					}
					prompts := populateConcurrentRead(b, idx)
					ctx := context.Background()
					stopWriters, batches := startEvictingWriters(ctx, idx, writers)
					defer stopWriters()

					var next, found atomic.Int64
					var wg sync.WaitGroup
					b.ReportAllocs()
					b.ResetTimer()
					batchesBefore := batches.Load()
					for g := 0; g < readers; g++ {
						wg.Add(1)
						go func() {
							defer wg.Done()
							var n int64
							for i := next.Add(1) - 1; i < int64(b.N); i = next.Add(1) - 1 {
								got, err := r.read(ctx, idx, prompts[i%concurrentReadPrompts])
								if err != nil {
									b.Error(err)
									return
								}
								n += int64(got)
							}
							found.Add(n)
						}()
					}
					wg.Wait()
					b.StopTimer()
					b.ReportMetric(float64(found.Load())/float64(b.N), "keys-found/op")
					// Writers run unthrottled, so a reader cost is only comparable beside
					// how much writing it shared the index with.
					b.ReportMetric(float64(batches.Load()-batchesBefore)/float64(b.N), "writer-batches/op")
				})
			}
		}
	}
}

// BenchmarkInMemoryResidencyAttributionMultiplePods is
// BenchmarkInMemoryResidencyAttribution with five pods holding every block.
// It reports the same per-key attribution plus the absolute live-heap total
// and the resident-key count. The pod cap of 8 fits the five pods per key
// without truncation. Runs only under KVINDEXER_SCALE_BENCH=1.
func BenchmarkInMemoryResidencyAttributionMultiplePods(b *testing.B) {
	if os.Getenv("KVINDEXER_SCALE_BENCH") != "1" {
		b.Skip("set KVINDEXER_SCALE_BENCH=1 to run the operating-point benches")
	}
	const (
		numKeys    = 1 << 20
		podsPerKey = 5
		batchSize  = 64
	)
	entries := make([]kvblock.PodEntry, podsPerKey)
	for p := range entries {
		entries[p] = kvblock.PodEntry{
			PodIdentifier: fmt.Sprintf("10.0.%d.%d:8000", p/256, p%256),
			DeviceTier:    "gpu",
		}
	}

	for _, tc := range []struct {
		name       string
		engineKeys bool
		reportAs   string
	}{
		{
			name:       "with-engine-keys",
			engineKeys: true,
			reportAs:   "total-B/key",
		},
		{
			name:       "request-keys-only",
			engineKeys: false,
			reportAs:   "mainstore-B/key",
		},
	} {
		b.Run(tc.name, func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				before := workload.ReadHeap()
				idx, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{
					Size:         numKeys * 2,
					PodCacheSize: 8,
				})
				if err != nil {
					b.Fatal(err)
				}
				ctx := context.Background()
				for base := uint64(1); base <= uint64(numKeys); base += batchSize {
					// The engine map stores subslices of keys, so each batch
					// needs its own backing array.
					keys := make([]kvblock.BlockHash, batchSize)
					for j := range keys {
						keys[j] = kvblock.BlockHash(base + uint64(j))
					}
					var eng []kvblock.BlockHash
					if tc.engineKeys {
						eng = keys
					}
					if err := idx.Add(ctx, eng, keys, entries); err != nil {
						b.Fatal(err)
					}
				}
				after := workload.ReadHeap()
				stats := idx.Stats()
				if stats.ResidentKeys != numKeys {
					b.Fatalf("resident keys %d, want %d", stats.ResidentKeys, numKeys)
				}
				if stats.TruncatedEntries != 0 {
					b.Fatalf("pod cap dropped %d entries; PodCacheSize must be at least podsPerKey", stats.TruncatedEntries)
				}
				total := workload.Delta(after.HeapAlloc, before.HeapAlloc)
				b.ReportMetric(float64(total)/float64(numKeys), tc.reportAs)
				b.ReportMetric(float64(total)/(1<<20), "heap-MB")
				b.ReportMetric(float64(stats.ResidentKeys), "resident-keys")
			}
		})
	}
}

// sharingSpec describes a prefix-sharing population: conversations of
// requests whose block sequences start with a common prefix, every block
// held by the conversation's podsPerKey pods. The prefix length and
// pods-per-key are exact, so each is its own average.
type sharingSpec struct {
	// prefixLen is the shared prefix every request of a conversation
	// re-adds; tailLen the unique blocks each request adds beyond it.
	prefixLen, tailLen int
	requestsPerConv    int
	podsPerKey         int
	numPods            int
	engineKeys         bool
}

// payloadBlocks is the input size: every request adds its whole
// prefix-plus-tail sequence, shared blocks included.
func (s sharingSpec) payloadBlocks(conversations int) int {
	return conversations * s.requestsPerConv * (s.prefixLen + s.tailLen)
}

// residentKeys is the distinct-key count the population leaves: one shared
// prefix per conversation plus one unique tail per request.
func (s sharingSpec) residentKeys(conversations int) int {
	return conversations * (s.prefixLen + s.requestsPerConv*s.tailLen)
}

// sharingKey derives a non-zero block hash from conversation and position.
// Distinct pairs collide with negligible probability, and the resident-key
// check in the benchmark below would catch a collision deterministically.
func sharingKey(conv, pos uint64) kvblock.BlockHash {
	x := (conv+1)*0x9e3779b97f4a7c15 ^ (pos+1)*0xbf58476d1ce4e5b9
	x ^= x >> 30
	x *= 0xbf58476d1ce4e5b9
	x ^= x >> 27
	x *= 0x94d049bb133111eb
	x ^= x >> 31
	return kvblock.BlockHash(x | 1) // never EmptyBlockHash
}

// populateSharing fills idx with a sharingSpec's population in Add batches
// of one event's worth of keys (64). Each batch is a fresh slice: the engine
// map stores subslices of the caller's request keys, so a reused buffer
// would corrupt earlier mappings. Returns payload blocks added and distinct
// keys resident.
func populateSharing(b *testing.B, idx *kvblock.InMemoryIndex, s sharingSpec, conversations int) (payload, resident int) {
	b.Helper()
	ctx := context.Background()
	const batchSize = 64
	entries := make([]kvblock.PodEntry, s.podsPerKey)
	for c := 0; c < conversations; c++ {
		for i := range entries {
			entries[i] = kvblock.PodEntry{
				PodIdentifier: workload.PodName((c*s.podsPerKey + i) % s.numPods),
				DeviceTier:    "gpu",
			}
		}
		for r := 0; r < s.requestsPerConv; r++ {
			for pos := 0; pos < s.prefixLen+s.tailLen; pos += batchSize {
				n := min(batchSize, s.prefixLen+s.tailLen-pos)
				chunk := make([]kvblock.BlockHash, n)
				for j := range chunk {
					// Prefix positions are shared across the conversation's
					// requests; tail positions are request-unique.
					p := uint64(pos + j)
					if p >= uint64(s.prefixLen) {
						p += uint64(r) * uint64(s.tailLen)
					}
					chunk[j] = sharingKey(uint64(c), p)
				}
				var eng []kvblock.BlockHash
				if s.engineKeys {
					eng = chunk
				}
				if err := idx.Add(ctx, eng, chunk, entries); err != nil {
					b.Fatal(err)
				}
			}
		}
	}
	return s.payloadBlocks(conversations), s.residentKeys(conversations)
}

// BenchmarkInMemoryResidencySharing reports steady-state bytes per payload
// block and per resident key for prefix-sharing populations: conversations
// of 16 requests whose blocks each sit on podsPerKey pods, at a fixed
// payload of 2^20 blocks added. The prefix=0 pods=1 rows reproduce
// BenchmarkInMemoryResidencyAttribution's flat population at the same input
// size and Add count; longer shared prefixes compress the same payload into
// fewer resident keys. Runs only under KVINDEXER_SCALE_BENCH=1.
func BenchmarkInMemoryResidencySharing(b *testing.B) {
	if os.Getenv("KVINDEXER_SCALE_BENCH") != "1" {
		b.Skip("set KVINDEXER_SCALE_BENCH=1 to run the operating-point benches")
	}
	const payload = 1 << 20
	for _, prefixLen := range []int{0, 64, 512} {
		for _, podsPerKey := range []int{1, 4} {
			for _, engineKeys := range []bool{false, true} {
				s := sharingSpec{
					prefixLen:       prefixLen,
					tailLen:         64,
					requestsPerConv: 16,
					podsPerKey:      podsPerKey,
					numPods:         96,
					engineKeys:      engineKeys,
				}
				name := fmt.Sprintf("prefix=%d/tail=%d/reqs=%d/pods=%d/engine=%v",
					s.prefixLen, s.tailLen, s.requestsPerConv, s.podsPerKey, s.engineKeys)
				b.Run(name, func(b *testing.B) {
					conversations := payload / (s.requestsPerConv * (s.prefixLen + s.tailLen))
					for i := 0; i < b.N; i++ {
						before := workload.ReadHeap()
						idx, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{
							Size:         payload * 2,
							PodCacheSize: s.podsPerKey,
						})
						if err != nil {
							b.Fatal(err)
						}
						added, resident := populateSharing(b, idx, s, conversations)
						after := workload.ReadHeap()
						stats := idx.Stats()
						if stats.ResidentKeys != resident {
							b.Fatalf("resident keys %d, want %d", stats.ResidentKeys, resident)
						}
						wantMappings := 0
						if s.engineKeys {
							wantMappings = resident
						}
						if stats.EngineMappings != wantMappings {
							b.Fatalf("engine mappings %d, want %d", stats.EngineMappings, wantMappings)
						}
						bytes := workload.Delta(after.HeapAlloc, before.HeapAlloc)
						b.ReportMetric(float64(bytes)/float64(added), "payload-B/block")
						b.ReportMetric(float64(bytes)/float64(resident), "resident-B/key")
						b.ReportMetric(float64(resident), "resident-keys")
					}
				})
			}
		}
	}
}

// startEvictingWriters starts writers that each add a 64-key batch of their
// own and evict it again, until the returned stop function runs.
// The counter it returns grows by one per batch added and evicted.
func startEvictingWriters(ctx context.Context, idx *kvblock.InMemoryIndex, writers int) (func(), *atomic.Int64) {
	stop := make(chan struct{})
	batches := &atomic.Int64{}
	var wg sync.WaitGroup
	for w := 0; w < writers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			entries := []kvblock.PodEntry{{PodIdentifier: workload.PodName(concurrentReadFleet + w), DeviceTier: "gpu"}}
			keys := make([]kvblock.BlockHash, concurrentReadBatch)
			base := 1<<62 | uint64(w)<<40 //#nosec G115 -- test data, w is a small worker index
			for j := range keys {
				keys[j] = kvblock.BlockHash(base + uint64(j) + 1)
			}
			for {
				select {
				case <-stop:
					return
				default:
				}
				_ = idx.Add(ctx, nil, keys, entries)
				_ = idx.Evict(ctx, kvblock.RequestKey, keys, entries)
				batches.Add(1)
			}
		}(w)
	}
	return func() {
		close(stop)
		wg.Wait()
	}, batches
}

// BenchmarkInMemoryIndexAddAtCapacity measures storing 64 new blocks in a full
// index, so each one evicts a request key. Lookups keep one block in four
// resident longer than the order of the stores would. With hashes=4, four
// engines report the same blocks under engine keys of their own, so the index
// needs four mappings for each request key.
func BenchmarkInMemoryIndexAddAtCapacity(b *testing.B) {
	const size, blocks = 1 << 16, 64
	for _, hashes := range []int{1, 4} {
		b.Run(fmt.Sprintf("hashes=%d", hashes), func(b *testing.B) {
			idx, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{Size: size, PodCacheSize: 10})
			if err != nil {
				b.Fatal(err)
			}
			engineKeys := make([]kvblock.BlockHash, blocks)
			requestKeys := make([]kvblock.BlockHash, blocks)
			fill := func(batch, engine int) {
				for j := range requestKeys {
					requestKeys[j] = kvblock.BlockHash(batch*blocks + j + 1)
					engineKeys[j] = requestKeys[j] + kvblock.BlockHash(engine)<<48
				}
			}
			ctx := context.Background()
			// Every batch is stored by all engines, one call each.
			store := func(call int) {
				fill(call/hashes, call%hashes)
				entry := kvblock.PodEntry{PodIdentifier: fmt.Sprintf("10.0.0.%d:8000", call%hashes), DeviceTier: "gpu"}
				if err := idx.Add(ctx, engineKeys, requestKeys, []kvblock.PodEntry{entry}); err != nil {
					b.Fatal(err)
				}
			}
			const full = size / blocks
			for call := range full * hashes {
				store(call)
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := range b.N {
				call := full*hashes + i
				if call%(4*hashes) == 0 {
					b.StopTimer()
					fill(call/hashes-full/2, 0)
					if _, err := idx.Lookup(ctx, requestKeys, nil); err != nil {
						b.Fatal(err)
					}
					b.StartTimer()
				}
				store(call)
			}
			b.ReportMetric(float64(idx.Stats().EngineMappings)/size, "mappings/key")
		})
	}
}
