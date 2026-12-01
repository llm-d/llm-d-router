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
	"testing"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// BenchmarkIndexHighCardinality measures 120 goroutines making 1000 mixed Add,
// Lookup and Evict calls each. The redis case runs against miniredis.
func BenchmarkIndexHighCardinality(b *testing.B) {
	backends := []struct {
		name    string
		factory func(testing.TB) kvblock.Index
	}{
		{"in_memory", createInMemoryIndexForTesting},
		{"cost_aware", createCostAwareIndexForTesting},
		{"instrumented", createInstrumentedIndexForTesting},
		{"redis", createRedisIndexForTesting},
	}

	for _, backend := range backends {
		b.Run(backend.name, func(b *testing.B) {
			index := backend.factory(b)
			ctx := b.Context()
			b.ReportAllocs()
			for b.Loop() {
				if _, err := runHighCardinalityWorkload(ctx, index, 1000, 120); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
