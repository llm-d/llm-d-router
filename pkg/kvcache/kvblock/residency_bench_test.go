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
	"fmt"
	"sync/atomic"
	"testing"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// BenchmarkInMemoryResidencyWrites uses fixed-size mutations over a warm index.
// Removal cycles include refilling so every iteration removes data.
func BenchmarkInMemoryResidencyWrites(b *testing.B) {
	for _, size := range []int{1, 64} {
		b.Run(fmt.Sprintf("add_%d", size), func(b *testing.B) {
			index, keys := populateIndex(b, size, 1)
			defer stopResidencyBenchmark(index)
			entries := []kvblock.PodEntry{{PodIdentifier: "10.0.0.0:8000", DeviceTier: "gpu"}}
			b.ReportAllocs()
			for b.Loop() {
				if err := index.Add(b.Context(), nil, keys, entries); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(fmt.Sprintf("parallel_add_%d", size), func(b *testing.B) {
			index, keys := populateIndex(b, size, 1)
			defer stopResidencyBenchmark(index)
			entries := []kvblock.PodEntry{{PodIdentifier: "10.0.0.0:8000", DeviceTier: "gpu"}}
			var failures atomic.Int64
			b.ReportAllocs()
			b.ResetTimer()
			b.RunParallel(func(pb *testing.PB) {
				for pb.Next() {
					if err := index.Add(b.Context(), nil, keys, entries); err != nil {
						failures.Add(1)
					}
				}
			})
			if failures.Load() != 0 {
				b.Fatal("parallel adds failed")
			}
		})
	}
	for _, tc := range []struct {
		name  string
		keys  int
		clear bool
	}{
		{name: "evict_refill_16", keys: 16},
		{name: "clear_refill_1024", keys: 1024, clear: true},
	} {
		b.Run(tc.name, func(b *testing.B) {
			index, keys := populateIndex(b, tc.keys, 1)
			defer stopResidencyBenchmark(index)
			entries := []kvblock.PodEntry{{PodIdentifier: "10.0.0.0:8000", DeviceTier: "gpu"}}
			b.ReportAllocs()
			for b.Loop() {
				var err error
				if tc.clear {
					err = index.Clear(b.Context(), entries[0].PodIdentifier)
				} else {
					err = index.Evict(b.Context(), kvblock.RequestKey, keys, entries)
				}
				if err != nil {
					b.Fatal(err)
				}
				if err := index.Add(b.Context(), nil, keys, entries); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// Keep the same benchmark source usable against the base revision.
func stopResidencyBenchmark(index *kvblock.InMemoryIndex) {
	if reporter, ok := any(index).(interface{ StopReportingResidency() }); ok {
		reporter.StopReportingResidency()
	}
}
