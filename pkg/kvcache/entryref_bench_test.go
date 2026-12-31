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
	"testing"

	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock/workload"
)

// BenchmarkMatchBlockKeysFiltered measures a match with a pod filter over the
// same fixture as BenchmarkMatchBlockKeys. The walked path resolves names for
// candidates; the materialized path resolves every returned entry. The
// materialized rows cover a backend without the walk capability.
func BenchmarkMatchBlockKeysFiltered(b *testing.B) {
	backends := []struct {
		name string
		wrap func(kvblock.Index) kvblock.Index
	}{
		{name: "walked", wrap: func(idx kvblock.Index) kvblock.Index { return idx }},
		{name: "materialized", wrap: func(idx kvblock.Index) kvblock.Index { return nonWalkerIndex{idx} }},
	}
	for _, backend := range backends {
		for _, numPods := range []int{8, 96, 100} {
			name := fmt.Sprintf("%s/keys=%d/pods=%d", backend.name, benchKeys, numPods)
			b.Run(name, func(b *testing.B) {
				idx, keys := benchIndex(b, numPods)
				filter := sets.New[string]()
				for p := 0; p < numPods/2; p++ {
					filter.Insert(workload.PodName(p))
				}
				indexer := benchMatcher(b, backend.wrap(idx))
				ctx := benchContext()
				want := filter.Len()
				b.ReportAllocs()
				for b.Loop() {
					matches, err := indexer.MatchBlockKeys(ctx, keys, filter)
					if err != nil {
						b.Fatal(err)
					}
					requireMatches(b, matches, want)
				}
			})
		}
	}
}
