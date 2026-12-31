//go:build invariants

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

package kvevents_test

import (
	"context"
	"fmt"
	"testing"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
)

// Each hash represents one retrievable block, irrespective of how many
// hashes the engine includes in the event. See llm-d/llm-d-router#2889.
func TestRetrievableUnit(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	for _, tc := range []struct {
		name, tier   string
		size, blocks int
	}{
		{"atomic", "CPU", 64, 1}, {"independent", "CPU", 16, 4}, {"gpu", "GPU", 16, 4}, {"two-large", "CPU", 64, 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := newKVCRHarness(t, ctx)
			size := tc.size * tc.blocks
			hashes := kvcrHashes(tc.blocks, 100)
			h.publish(t, ctx, "p", kvcrBlockStored(hashes, nil, kvcrTokens(size), tc.size, tc.tier, ""))
			for n := 0; n <= size; n += kvcrBlockSize {
				t.Run(fmt.Sprint(n), func(t *testing.T) {
					tokens := kvcrTokens(size + 1)
					tokens[n] = 999
					m := h.matches(t, ctx, tokens)["p"]
					want := n / tc.size * (tc.size / kvcrBlockSize)
					tier := "cpu"
					if tc.tier == "GPU" {
						tier = "gpu"
					}
					t.Logf("shared=%d tier=%s credited=%d want=%d confirmed=%d score=%g", n, tier, m.BlocksByTier[tier], want, m.ConfirmedBlocks, m.WeightedScore)
					if m.BlocksByTier[tier] != want || m.ConfirmedBlocks != want || (want == 0 && m.WeightedScore != 0) || (want > 0 && m.WeightedScore <= 0) {
						t.Error("credit must reflect complete retrievable units")
					}
				})
			}
			if tc.name == "atomic" {
				t.Run("remove", func(t *testing.T) {
					h.publish(t, ctx, "p", kvcrBlockRemoved(hashes, "CPU", ""))
					if m := h.matches(t, ctx, kvcrTokens(65))["p"]; m.MatchedBlocks != 0 || m.WeightedScore != 0 {
						t.Errorf("removed engine hash still earns credit: %+v", m)
					}
				})
			}
		})
	}
}
