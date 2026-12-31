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

package preciseprefixcache

import (
	"context"
	"maps"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// TierSource gives the cached prefix of a request on cache tiers that an
// engine does not report block by block, for example a cache server that all
// pods of a node read. The producer writes the result into
// PrefixCacheMatchInfo.CachedBlocksByTier.
type TierSource interface {
	// TierPrefixTokens returns, for each endpoint, the number of prompt
	// tokens from the first token until the first token that the endpoint
	// cannot read from the tier, for each tier that the source reports. An
	// endpoint or a tier with no data is absent. The producer keeps, for each
	// tier, the larger of this value and the value that it already has. The call is in the data
	// scope of the producer: on the endpoints, the source can read the
	// attributes that the producer consumes, of which the Topology attribute
	// (see TierSourceHost.TopologyDataKey).
	TierPrefixTokens(ctx context.Context, request *scheduling.InferenceRequest, endpoints []scheduling.Endpoint) map[datalayer.ID]map[string]int
}

// TierSourceHost is the part of the producer that a TierSource uses.
type TierSourceHost interface {
	// AddTierSource registers a source. Call it before the first request.
	AddTierSource(s TierSource)
	// KVBlockIndex returns the index of the producer, so a source can keep
	// its entries in the same index.
	KVBlockIndex() kvblock.Index
	// TopologyDataKey returns the key of the Topology attribute that the
	// producer consumes as an optional input. A source reads the attribute
	// with this key to find the node of an endpoint. The attribute is absent
	// when no topology-extractor with that name is configured.
	TopologyDataKey() plugin.DataKey
}

var _ TierSourceHost = &Producer{}

// AddTierSource implements TierSourceHost.
func (p *Producer) AddTierSource(s TierSource) {
	p.tierSources = append(p.tierSources, s)
}

// KVBlockIndex implements TierSourceHost.
func (p *Producer) KVBlockIndex() kvblock.Index { return p.kvBlockIndex }

// TopologyDataKey implements TierSourceHost.
func (p *Producer) TopologyDataKey() plugin.DataKey { return p.topoKey }

// tierSourceTokens asks each source once for the request. The result has one
// map for each source that has data.
func (p *Producer) tierSourceTokens(ctx context.Context, request *scheduling.InferenceRequest,
	endpoints []scheduling.Endpoint,
) []map[datalayer.ID]map[string]int {
	var out []map[datalayer.ID]map[string]int
	for _, src := range p.tierSources {
		if byEndpoint := src.TierPrefixTokens(ctx, request, endpoints); len(byEndpoint) > 0 {
			out = append(out, byEndpoint)
		}
	}
	return out
}

// mergeTierSources writes the tiers of every source into the info of one
// endpoint. It returns info itself when no source has data for the endpoint.
func mergeTierSources(info *attrprefix.PrefixCacheMatchInfo, id datalayer.ID,
	bySource []map[datalayer.ID]map[string]int,
) *attrprefix.PrefixCacheMatchInfo {
	for _, byEndpoint := range bySource {
		info = mergeTierSource(info, byEndpoint[id])
	}
	return info
}

// applyTierSources merges the tiers of each source into the results.
func (p *Producer) applyTierSources(ctx context.Context, request *scheduling.InferenceRequest,
	endpoints []scheduling.Endpoint, results []endpointResult,
) {
	bySource := p.tierSourceTokens(ctx, request, endpoints)
	if len(bySource) == 0 {
		return
	}
	for i := range results {
		md := results[i].endpoint.GetMetadata()
		if md == nil {
			continue
		}
		results[i].info = mergeTierSources(results[i].info, md.ID, bySource)
	}
}

// mergeTierSource writes the tiers of a source into info. A tier gets the
// larger of the value that info already has and the value of the source, so
// no source decreases or erases the value of another one: two caches can
// report the same tier name for one endpoint. The unweighted cached-block
// counts grow to the longest tier. The weighted MatchBlocks does not change.
func mergeTierSource(info *attrprefix.PrefixCacheMatchInfo, tokens map[string]int) *attrprefix.PrefixCacheMatchInfo {
	if info == nil || len(tokens) == 0 || info.BlockSizeTokens() <= 0 {
		return info
	}
	tiers := maps.Clone(info.CachedBlocksByTier())
	if tiers == nil {
		tiers = map[string]int{}
	}
	longest := 0
	for tier, n := range tokens {
		blocks := min(n/info.BlockSizeTokens(), info.TotalBlocks())
		if blocks > tiers[tier] {
			tiers[tier] = blocks
		}
		longest = max(longest, blocks)
	}
	cached := max(info.CachedBlockCount(), longest)
	confirmed := max(info.ConfirmedCachedBlockCount(), longest)
	out := attrprefix.NewPrefixCacheMatchInfo(info.MatchBlocks(), info.TotalBlocks(), info.BlockSizeTokens()).
		WithCachedBlockCount(cached).
		WithConfirmedCachedBlockCount(confirmed).
		WithCachedBlocksByTier(tiers)
	if mm := info.MM(); mm != nil {
		out.WithMM(*mm)
	}
	return out
}
