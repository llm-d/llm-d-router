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

package restorecost

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/kvcache"
)

// newRestoreCost has 128 KiB of KV per token (Llama 3 8B in bf16), 40 GB/s from
// CPU memory to one GPU and 5 GB/s from a filesystem.
func newRestoreCost() *RestoreCost {
	return &RestoreCost{
		BytesPerToken: 128 << 10,
		Tiers: map[string]TierTransfer{
			kvcache.CPUTier: {WeightedBytes: 40e9, WeightedSeconds: 1},
			"1:fs":          {WeightedBytes: 5e9, WeightedSeconds: 1},
		},
	}
}

func TestSecondsPerToken(t *testing.T) {
	tests := []struct {
		name   string
		tier   string
		shards int
		want   float64
	}{
		{name: "cpu_load_by_one_worker", tier: kvcache.CPUTier, shards: 1, want: 3.2768e-6},
		{name: "cpu_load_split_over_four_workers", tier: kvcache.CPUTier, shards: 4, want: 0.8192e-6},
		{name: "fs_read_and_cpu_load", tier: "1:fs", shards: 1, want: 29.4912e-6},
		{name: "fs_read_is_not_split", tier: "1:fs", shards: 4, want: 27.0336e-6},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, ok := newRestoreCost().SecondsPerToken(tt.tier, tt.shards)
			require.True(t, ok)
			assert.InEpsilon(t, tt.want, got, 1e-9)
		})
	}
}

func TestSecondsPerToken_NotMeasured(t *testing.T) {
	noTokenSize := newRestoreCost()
	noTokenSize.BytesPerToken = 0
	noLoad := newRestoreCost()
	delete(noLoad.Tiers, kvcache.CPUTier)
	tests := []struct {
		name   string
		cost   *RestoreCost
		tier   string
		shards int
	}{
		{name: "no_attribute", tier: kvcache.CPUTier, shards: 1},
		{name: "unknown_token_size", cost: noTokenSize, tier: kvcache.CPUTier, shards: 1},
		{name: "tier_never_read", cost: newRestoreCost(), tier: "2:obj", shards: 1},
		{name: "fs_read_without_a_cpu_load", cost: noLoad, tier: "1:fs", shards: 1},
		{name: "zero_shards", cost: newRestoreCost(), tier: kvcache.CPUTier},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ok := tt.cost.SecondsPerToken(tt.tier, tt.shards)
			assert.False(t, ok)
		})
	}
}

func TestClone_CopiesTiers(t *testing.T) {
	cost := newRestoreCost()
	clone := cost.Clone().(*RestoreCost)
	assert.Equal(t, cost, clone)
	delete(clone.Tiers, "1:fs")
	assert.Contains(t, cost.Tiers, "1:fs")
}
