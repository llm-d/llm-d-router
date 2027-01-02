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

package kvevents //nolint:testpackage // tests use the unexported hashCounts

import (
	"maps"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/stretchr/testify/require"
)

// TestHashCountsMatchesMap runs random references against a map of counts, over few
// hashes, so that their counts pass maxSlotCount, and over many, so that the segments
// grow and their probe runs wrap.
func TestHashCountsMatchesMap(t *testing.T) {
	for _, tc := range []struct {
		name   string
		hashes int
		ops    int
		hash   func(i int) uint64
	}{
		{name: "few_sequential", hashes: 5, ops: 40000, hash: func(i int) uint64 { return uint64(i) }},
		{name: "many_sequential", hashes: 20000, ops: 200000, hash: func(i int) uint64 { return uint64(i) }},
		{name: "many_with_equal_low_bits", hashes: 20000, ops: 200000, hash: func(i int) uint64 { return uint64(i) << 40 }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewPCG(1, 2)) //#nosec G404 -- test data
			counts, want, highest := &hashCounts{}, map[uint64]int{}, 0
			for op := range tc.ops {
				hash := tc.hash(rng.IntN(tc.hashes))
				// The table fills in the first half and drains in the second.
				if rng.IntN(10) < 6 == (op < tc.ops/2) {
					counts.add(hash)
					want[hash]++
				} else {
					held, last := counts.remove(hash)
					require.Equal(t, want[hash] > 0, held)
					require.Equal(t, want[hash] == 1, last)
					if want[hash]--; want[hash] <= 0 {
						delete(want, hash)
					}
				}
				require.Equal(t, want[hash] > 0, counts.holds(hash))
				require.Equal(t, len(want), counts.len())
				highest = max(highest, want[hash])
			}
			require.Equal(t, tc.hashes < 100, highest > 2*maxSlotCount)
			got := slices.Sorted(counts.all)
			require.Equal(t, slices.Sorted(maps.Keys(want)), got)
			for hash, count := range want {
				require.True(t, counts.holds(hash))
				require.Equal(t, max(0, count-maxSlotCount), counts.extra[hash])
			}
		})
	}
}

// TestHashCountsReusesSlots replaces hashes at a constant count, which must not grow
// the table.
func TestHashCountsReusesSlots(t *testing.T) {
	counts := &hashCounts{}
	const held = 20000
	for i := range uint64(10 * held) {
		counts.add(i)
		if i >= held {
			counts.remove(i - held)
		}
	}
	require.Equal(t, held, counts.len())
	slots := 0
	for i := range counts.segments {
		slots += len(counts.segments[i].hashes)
	}
	require.Less(t, slots, 3*held)
}

func TestHashCountsAllStops(t *testing.T) {
	counts := &hashCounts{}
	for i := range uint64(2 * wholeHashes) {
		counts.add(i)
	}
	visits := 0
	for range counts.all {
		visits++
		break
	}
	require.Equal(t, 1, visits)
}
