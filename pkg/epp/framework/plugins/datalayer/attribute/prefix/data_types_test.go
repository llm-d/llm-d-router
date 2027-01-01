/*
Copyright 2025 The llm-d Authors.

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

package prefix

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
)

func TestReusablePrefixTokensDataKeyUsesProducerName(t *testing.T) {
	key := ReusablePrefixTokensDataKey.WithNonEmptyProducerName("source")

	assert.Equal(t, plugin.NewDataKey("ReusablePrefixTokensDataKey", "source").String(), key.String())
}

func TestPrefixCacheMatchInfo_CachedBlockCountDefaultsToMatchBlocks(t *testing.T) {
	info := NewPrefixCacheMatchInfo(5, 10, 16)
	assert.Equal(t, 5, info.MatchBlocks())
	assert.Equal(t, 10, info.TotalBlocks())
	assert.Equal(t, 16, info.BlockSizeTokens())
	// Unset cachedBlockCount mirrors matchBlocks so existing producers and
	// consumers keep their current behavior.
	assert.Equal(t, 5, info.CachedBlockCount())
	assert.Equal(t, 5, info.ConfirmedCachedBlockCount())
}

func TestPrefixCacheMatchInfo_TotalTokens(t *testing.T) {
	info := NewPrefixCacheMatchInfo(5952, 7200, 1).WithCachedBlockCount(0)
	_, present := info.TotalTokens()
	require.False(t, present)
	info.WithTotalTokens(7200)
	clone := info.Clone().(*PrefixCacheMatchInfo)
	total, present := clone.TotalTokens()
	require.True(t, present)
	require.Equal(t, 7200, total)
	require.Zero(t, clone.CachedBlockCount())
	clone.WithTotalTokens(0)
	total, _ = info.TotalTokens()
	require.Equal(t, 7200, total)
	zero, present := clone.TotalTokens()
	require.True(t, present)
	require.Zero(t, zero)
}

func TestPrefixCacheMatchInfo_WithCachedBlockCount(t *testing.T) {
	info := NewPrefixCacheMatchInfo(192, 256, 16).WithCachedBlockCount(240)
	// matchBlocks keeps the tier-weighted ranking value; cachedBlockCount holds
	// the unweighted literal count.
	assert.Equal(t, 192, info.MatchBlocks())
	assert.Equal(t, 240, info.CachedBlockCount())
	assert.Equal(t, 240, info.ConfirmedCachedBlockCount())
}

func TestPrefixCacheMatchInfo_WithConfirmedCachedBlockCount(t *testing.T) {
	info := NewPrefixCacheMatchInfo(192, 256, 16).
		WithCachedBlockCount(240).
		WithConfirmedCachedBlockCount(224)

	assert.Equal(t, 240, info.CachedBlockCount())
	assert.Equal(t, 224, info.ConfirmedCachedBlockCount())
}

func TestPrefixCacheMatchInfo_CloneCopiesCachedBlockCounts(t *testing.T) {
	orig := NewPrefixCacheMatchInfo(192, 256, 16).
		WithCachedBlockCount(240).
		WithConfirmedCachedBlockCount(224)
	clone, ok := orig.Clone().(*PrefixCacheMatchInfo)
	require.True(t, ok)
	assert.Equal(t, orig.MatchBlocks(), clone.MatchBlocks())
	assert.Equal(t, orig.TotalBlocks(), clone.TotalBlocks())
	assert.Equal(t, orig.BlockSizeTokens(), clone.BlockSizeTokens())
	assert.Equal(t, orig.CachedBlockCount(), clone.CachedBlockCount())
	assert.Equal(t, orig.ConfirmedCachedBlockCount(), clone.ConfirmedCachedBlockCount())

	// Mutating the clone must not affect the original.
	clone.WithCachedBlockCount(1)
	clone.WithConfirmedCachedBlockCount(2)
	assert.Equal(t, 240, orig.CachedBlockCount())
	assert.Equal(t, 224, orig.ConfirmedCachedBlockCount())
	assert.Equal(t, 1, clone.CachedBlockCount())
	assert.Equal(t, 2, clone.ConfirmedCachedBlockCount())
}

func TestPrefixCacheMatchInfo_CachedBlocksByTierDefaultsToNil(t *testing.T) {
	info := NewPrefixCacheMatchInfo(5, 10, 16)
	// Nil distinguishes producers without tier data from a producer that saw
	// zero cached blocks in every tier.
	assert.Nil(t, info.CachedBlocksByTier())
}

func TestPrefixCacheMatchInfo_WithCachedBlocksByTier(t *testing.T) {
	info := NewPrefixCacheMatchInfo(5, 10, 16).WithCachedBlocksByTier(map[string]int{"gpu": 3, "cpu": 2})
	assert.Equal(t, map[string]int{"gpu": 3, "cpu": 2}, info.CachedBlocksByTier())

	empty := NewPrefixCacheMatchInfo(0, 10, 16).WithCachedBlocksByTier(map[string]int{})
	assert.NotNil(t, empty.CachedBlocksByTier())
	assert.Empty(t, empty.CachedBlocksByTier())
}

func TestPrefixCacheMatchInfo_CloneDeepCopiesCachedBlocksByTier(t *testing.T) {
	orig := NewPrefixCacheMatchInfo(5, 10, 16).WithCachedBlocksByTier(map[string]int{"gpu": 3, "cpu": 2})
	clone, ok := orig.Clone().(*PrefixCacheMatchInfo)
	require.True(t, ok)
	assert.Equal(t, orig.CachedBlocksByTier(), clone.CachedBlocksByTier())

	// Mutating the clone's map must not affect the original.
	clone.CachedBlocksByTier()["gpu"] = 99
	assert.Equal(t, 3, orig.CachedBlocksByTier()["gpu"])

	nilClone, ok := NewPrefixCacheMatchInfo(5, 10, 16).Clone().(*PrefixCacheMatchInfo)
	require.True(t, ok)
	assert.Nil(t, nilClone.CachedBlocksByTier())
}

func TestPrefixCacheMatchInfo_MM(t *testing.T) {
	tests := []struct {
		name      string
		info      *PrefixCacheMatchInfo
		wantMatch int
		wantTotal int
		wantBlock int
		wantMM    *MMMatchInfo
	}{
		{
			name:      "constructor leaves mm nil",
			info:      NewPrefixCacheMatchInfo(5, 10, 16),
			wantMatch: 5, wantTotal: 10, wantBlock: 16, wantMM: nil,
		},
		{
			name:      "WithMM attaches non-zero",
			info:      NewPrefixCacheMatchInfo(5, 10, 16).WithMM(MMMatchInfo{MatchBlocks: 2, MatchTokens: 24}),
			wantMatch: 5, wantTotal: 10, wantBlock: 16, wantMM: &MMMatchInfo{MatchBlocks: 2, MatchTokens: 24},
		},
		{
			name:      "WithMM(zero) attaches present-but-zero",
			info:      NewPrefixCacheMatchInfo(5, 10, 16).WithMM(MMMatchInfo{}),
			wantMatch: 5, wantTotal: 10, wantBlock: 16, wantMM: &MMMatchInfo{},
		},
		{
			name:      "clone preserves nil mm",
			info:      NewPrefixCacheMatchInfo(5, 10, 16).Clone().(*PrefixCacheMatchInfo),
			wantMatch: 5, wantTotal: 10, wantBlock: 16, wantMM: nil,
		},
		{
			name:      "clone preserves mm",
			info:      NewPrefixCacheMatchInfo(7, 12, 64).WithMM(MMMatchInfo{MatchBlocks: 3, MatchTokens: 180}).Clone().(*PrefixCacheMatchInfo),
			wantMatch: 7, wantTotal: 12, wantBlock: 64, wantMM: &MMMatchInfo{MatchBlocks: 3, MatchTokens: 180},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.wantMatch, tt.info.MatchBlocks())
			assert.Equal(t, tt.wantTotal, tt.info.TotalBlocks())
			assert.Equal(t, tt.wantBlock, tt.info.BlockSizeTokens())
			assert.Equal(t, tt.wantMM, tt.info.MM())
		})
	}
}

func TestPrefixCacheMatchInfo_CachedBlocksForTierAndOverflow(t *testing.T) {
	noTier := NewPrefixCacheMatchInfo(5, 10, 16)
	assert.False(t, noTier.HasTierData())
	_, ok := noTier.CachedBlocksForTier("gpu")
	assert.False(t, ok)
	noTierCalls := 0
	noTier.RangeCachedBlocksByTier(func(string, int) { noTierCalls++ })
	assert.Zero(t, noTierCalls)

	emptyTier := NewPrefixCacheMatchInfo(0, 10, 16).WithCachedBlocksByTier(map[string]int{})
	assert.True(t, emptyTier.HasTierData())
	_, ok = emptyTier.CachedBlocksForTier("gpu")
	assert.False(t, ok)
	assert.NotNil(t, emptyTier.CachedBlocksByTier())
	assert.Empty(t, emptyTier.CachedBlocksByTier())

	inline := NewPrefixCacheMatchInfo(5, 10, 16).WithCachedBlocksByTier(map[string]int{
		"gpu":               3,
		"cpu":               2,
		SpeculativeTierKey:  4,
		kvcache.NodeCPUTier: 5,
	})
	assert.True(t, inline.HasTierData())
	v, ok := inline.CachedBlocksForTier("gpu")
	assert.True(t, ok)
	assert.Equal(t, 3, v)
	v, ok = inline.CachedBlocksForTier("cpu")
	assert.True(t, ok)
	assert.Equal(t, 2, v)
	v, ok = inline.CachedBlocksForTier(kvcache.NodeCPUTier)
	assert.True(t, ok)
	assert.Equal(t, 5, v)
	v, ok = inline.CachedBlocksForTier(SpeculativeTierKey)
	assert.True(t, ok)
	assert.Equal(t, 4, v)
	_, ok = inline.CachedBlocksForTier("storage")
	assert.False(t, ok)
	wantInline := map[string]int{"gpu": 3, "cpu": 2, SpeculativeTierKey: 4, kvcache.NodeCPUTier: 5}
	assert.Equal(t, wantInline, inline.CachedBlocksByTier())

	seenInline := map[string]int{}
	inline.RangeCachedBlocksByTier(func(tier string, blocks int) { seenInline[tier] = blocks })
	assert.Equal(t, wantInline, seenInline)

	// The producer reuses one match info across endpoints.
	next := inline.Clone().(*PrefixCacheMatchInfo).WithCachedBlocksByTier(map[string]int{"cpu": 2})
	_, ok = next.CachedBlocksForTier(kvcache.NodeCPUTier)
	assert.False(t, ok)
	assert.Equal(t, wantInline, inline.CachedBlocksByTier())

	// Passing nil clears prior inline tier state.
	cleared := inline.Clone().(*PrefixCacheMatchInfo).WithCachedBlocksByTier(nil)
	assert.False(t, cleared.HasTierData())
	assert.Nil(t, cleared.CachedBlocksByTier())
	_, ok = cleared.CachedBlocksForTier("gpu")
	assert.False(t, ok)

	overflow := NewPrefixCacheMatchInfo(5, 10, 16).WithCachedBlocksByTier(map[string]int{
		"gpu":     2,
		"storage": 7,
	})
	assert.True(t, overflow.HasTierData())
	v, ok = overflow.CachedBlocksForTier("storage")
	assert.True(t, ok)
	assert.Equal(t, 7, v)
	assert.Equal(t, map[string]int{"gpu": 2, "storage": 7}, overflow.CachedBlocksByTier())
	seenOverflow := map[string]int{}
	overflow.RangeCachedBlocksByTier(func(tier string, blocks int) { seenOverflow[tier] = blocks })
	assert.Equal(t, map[string]int{"gpu": 2, "storage": 7}, seenOverflow)

	// Clone must deep-copy the overflow map so mutations stay isolated.
	overflowClone, ok := overflow.Clone().(*PrefixCacheMatchInfo)
	require.True(t, ok)
	overflowClone.CachedBlocksByTier()["storage"] = 99
	v, ok = overflow.CachedBlocksForTier("storage")
	assert.True(t, ok)
	assert.Equal(t, 7, v)

	for _, count := range []int{math.MaxInt32 + 1, math.MinInt32 - 1} {
		bounded := NewPrefixCacheMatchInfo(5, 10, 16).WithCachedBlocksByTier(map[string]int{"gpu": count})
		assert.True(t, bounded.HasTierData())
		v, ok = bounded.CachedBlocksForTier("gpu")
		assert.True(t, ok)
		assert.Equal(t, count, v)
		assert.Equal(t, map[string]int{"gpu": count}, bounded.CachedBlocksByTier())
	}
}

func TestPrefixCacheMatchInfo_ResetClearsPriorState(t *testing.T) {
	info := NewPrefixCacheMatchInfo(5, 10, 16).
		WithCachedBlockCount(8).
		WithCachedTokens(0).
		WithConfirmedCachedBlockCount(6).
		WithCachedBlocksByTier(map[string]int{"gpu": 3, "storage": 2}).
		WithMM(MMMatchInfo{MatchBlocks: 2, MatchTokens: 32})

	assert.Zero(t, info.CachedTokens())
	info.Reset(1, 4, 64)
	assert.Equal(t, 64, info.CachedTokens())
	assert.Equal(t, 1, info.MatchBlocks())
	assert.Equal(t, 4, info.TotalBlocks())
	assert.Equal(t, 64, info.BlockSizeTokens())
	assert.Equal(t, 1, info.CachedBlockCount())
	assert.Equal(t, 1, info.ConfirmedCachedBlockCount())
	assert.Nil(t, info.CachedBlocksByTier())
	assert.Nil(t, info.MM())
}

func TestPrefixCacheMatchInfo_CloneInlineSingleAlloc(t *testing.T) {
	info := NewPrefixCacheMatchInfo(5, 10, 16).
		WithCachedBlocksByTier(map[string]int{"gpu": 3, "cpu": 2, kvcache.NodeCPUTier: 5}).
		WithMM(MMMatchInfo{MatchBlocks: 1, MatchTokens: 16})

	allocs := testing.AllocsPerRun(100, func() {
		_ = info.Clone()
	})
	assert.Equal(t, float64(1), allocs, "Clone with standard tiers and MM must allocate only the struct")
}

func BenchmarkPrefixCacheMatchInfoPublish(b *testing.B) {
	for _, tt := range []struct {
		name  string
		tiers map[string]int
	}{
		{"private", map[string]int{kvcache.GPUTier: 1, kvcache.CPUTier: 2}},
		{"shared", map[string]int{kvcache.GPUTier: 1, kvcache.NodeCPUTier: 2}},
		{"both", map[string]int{kvcache.GPUTier: 1, kvcache.CPUTier: 1, kvcache.NodeCPUTier: 2}},
	} {
		b.Run(tt.name, func(b *testing.B) {
			ep := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: fwkdl.ID{Namespace: "default", Name: "pod-0"}}, nil, nil)
			slot := fwkdl.NewSlot[*PrefixCacheMatchInfo](PrefixCacheMatchInfoDataKey)
			var info PrefixCacheMatchInfo
			b.ReportAllocs()
			for b.Loop() {
				info.Reset(2, 8, 16).WithCachedBlocksByTier(tt.tiers)
				slot.Put(ep, &info)
			}
		})
	}
}

type nonPeekingEndpoint struct {
	fwksched.Endpoint
	gets int
}

func (e *nonPeekingEndpoint) Get(key plugin.DataKey) (fwkdl.Cloneable, bool) {
	e.gets++
	return e.Endpoint.Get(key)
}

func TestPeekAttribute(t *testing.T) {
	key := PrefixCacheMatchInfoDataKey
	ep := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		ID: fwkdl.ID{Namespace: "default", Name: "pod-0"},
	}, nil, nil)
	ep.Put(key, NewPrefixCacheMatchInfo(4, 8, 16))

	// Direct endpoint supports Peek and returns the same stored pointer.
	first, ok := PeekAttribute(ep, key)
	require.True(t, ok)
	second, ok := PeekAttribute(ep, key)
	require.True(t, ok)
	assert.Same(t, first, second)

	// ScoredEndpoint is unwrapped so Peek still avoids cloning.
	scored := &fwksched.ScoredEndpoint{Endpoint: ep, Score: 1.0}
	fromScored, ok := PeekAttribute(scored, key)
	require.True(t, ok)
	assert.Same(t, first, fromScored)

	// Non-peeking wrapper falls back to Get.
	fallback := &nonPeekingEndpoint{Endpoint: ep}
	got, ok := PeekAttribute(fallback, key)
	require.True(t, ok)
	assert.NotSame(t, first, got)
	assert.Equal(t, 1, fallback.gets)

	// Nil endpoint and missing key return false.
	_, ok = PeekAttribute(nil, key)
	assert.False(t, ok)
	_, ok = PeekAttribute(ep, ReusablePrefixTokensDataKey)
	assert.False(t, ok)
}
