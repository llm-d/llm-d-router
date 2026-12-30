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
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// TierPlacement is a run of prompt tokens that one cache location holds. A
// source reports the placements of a request as a sparse list: a location
// can hold tokens 256 to 512 of the prompt and not tokens 0 to 256.
type TierPlacement struct {
	// LocationID identifies the cache location, for example the memory of
	// one cache server, or a storage backend that many servers read. Two
	// placements with the same LocationID are in the same location.
	LocationID string
	// Generation identifies the life of the contents of the location. It
	// changes when the location loses its contents, for example when a cache
	// server starts again. It is empty when the source has no signal for
	// this. The producer does not read it: it is for a consumer that keeps
	// placements longer than one request.
	Generation string
	// Tier is the device tier name of the location in
	// PrefixCacheMatchInfo.CachedBlocksByTier.
	Tier string
	// StartToken and EndToken are the token range [StartToken, EndToken) of
	// the prompt that the location holds. The source reports a range only
	// when the location can supply all its tokens (for a sharded engine, the
	// data of every rank).
	StartToken int
	EndToken   int
}

// TierPlacements is the result of a TierSource for one request.
type TierPlacements struct {
	// Placements are the token ranges of the prompt in each location. The
	// list is sparse and has no order.
	Placements []TierPlacement
	// Readers gives, for each endpoint, the LocationIDs that the endpoint
	// can read, in the order in which the endpoint reads them. An endpoint
	// with no data is absent.
	Readers map[datalayer.ID][]string
}

// TierSource gives the placements of a request on cache tiers that an
// engine does not report block by block, for example a cache server that all
// pods of a node read. The producer matches the placements against each
// endpoint and writes the result into
// PrefixCacheMatchInfo.CachedBlocksByTier.
type TierSource interface {
	// TierPlacements returns the token ranges of the prompt that each
	// location holds, and the locations that each endpoint reads. A range is
	// in the result when its location holds it, also when the location does
	// not hold the tokens before it. The result is nil when the source has
	// no data. The call is in the data scope of the producer: on the
	// endpoints, the source can read the attributes that the producer
	// consumes, of which the Topology attribute (see
	// TierSourceHost.TopologyDataKey).
	//
	// The producer matches the result for each endpoint (see
	// matchTierPlacements).
	TierPlacements(ctx context.Context, request *scheduling.InferenceRequest, endpoints []scheduling.Endpoint) *TierPlacements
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

// tierPlacementSet is the result of one source, with the placements of each
// location together.
type tierPlacementSet struct {
	readers    map[datalayer.ID][]string
	byLocation map[string][]TierPlacement
}

// covering returns the placement of the location that holds the token.
func (s *tierPlacementSet) covering(location string, token int) (TierPlacement, bool) {
	for _, p := range s.byLocation[location] {
		if p.StartToken <= token && token < p.EndToken {
			return p, true
		}
	}
	return TierPlacement{}, false
}

// tierSourcePlacements asks each source once for the request. The result has
// one set for each source that has data.
func (p *Producer) tierSourcePlacements(ctx context.Context, request *scheduling.InferenceRequest,
	endpoints []scheduling.Endpoint,
) []*tierPlacementSet {
	var out []*tierPlacementSet
	for _, src := range p.tierSources {
		res := src.TierPlacements(ctx, request, endpoints)
		if res == nil || len(res.Readers) == 0 || len(res.Placements) == 0 {
			continue
		}
		set := &tierPlacementSet{readers: res.Readers, byLocation: make(map[string][]TierPlacement, len(res.Placements))}
		for _, pl := range res.Placements {
			if pl.EndToken > pl.StartToken && pl.Tier != "" {
				set.byLocation[pl.LocationID] = append(set.byLocation[pl.LocationID], pl)
			}
		}
		out = append(out, set)
	}
	return out
}

// mergeTierSources writes the tiers of every source into the info of one
// endpoint. It returns info itself when no source has data for the endpoint.
func mergeTierSources(info *attrprefix.PrefixCacheMatchInfo, id datalayer.ID,
	bySource []*tierPlacementSet,
) *attrprefix.PrefixCacheMatchInfo {
	for _, set := range bySource {
		info = mergeTierReach(info, matchTierPlacements(info, set, set.readers[id]))
	}
	return info
}

// applyTierSources merges the tiers of each source into the results.
func (p *Producer) applyTierSources(ctx context.Context, request *scheduling.InferenceRequest,
	endpoints []scheduling.Endpoint, results []endpointResult,
) {
	bySource := p.tierSourcePlacements(ctx, request, endpoints)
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

// matchTierPlacements follows the read order of one endpoint through the
// placements of a source. It starts at the end of the prefix that the
// endpoint has on GPU. At each step it takes the first location of the read
// order that holds the token at the position, and moves the position to the
// end of that placement. It stops at the first token that no location of the
// endpoint holds.
//
// The start is a token inside a placement and not the start of a placement:
// with 272 tokens on GPU and a placement of tokens 256 to 512, the endpoint
// reads that placement and the position moves to 512. A placement of tokens
// 256 to 512 thus counts when no location holds tokens 0 to 256, on the
// condition that the GPU prefix reaches token 256.
//
// The result gives, for each tier, the last position in tokens that a
// location of that tier reached. It is nil when the position did not move.
func matchTierPlacements(info *attrprefix.PrefixCacheMatchInfo, set *tierPlacementSet, order []string) map[string]int {
	if info == nil || set == nil || len(order) == 0 || info.BlockSizeTokens() <= 0 {
		return nil
	}
	gpuBlocks, _ := info.CachedBlocksForTier(kvcache.GPUTier)
	pos := gpuBlocks * info.BlockSizeTokens()
	total := info.TotalBlocks() * info.BlockSizeTokens()
	var reach map[string]int
	for pos < total {
		moved := false
		for _, location := range order {
			pl, ok := set.covering(location, pos)
			if !ok {
				continue
			}
			pos = pl.EndToken
			if reach == nil {
				reach = map[string]int{}
			}
			reach[pl.Tier] = pos
			moved = true
			break
		}
		if !moved {
			break
		}
	}
	return reach
}

// mergeTierReach writes the result of matchTierPlacements into info. The
// value of a tier is the number of blocks from the first block of the prompt
// until the position that the tier reached: the endpoint has these blocks
// when it reads its GPU prefix and then the tiers up to this one. A tier
// gets the larger of the value that info already has and this value, so no
// source decreases or erases the value of another one: two caches can report
// the same tier name for one endpoint. The unweighted cached-block counts
// grow to the longest tier. The weighted MatchBlocks does not change.
func mergeTierReach(info *attrprefix.PrefixCacheMatchInfo, tokens map[string]int) *attrprefix.PrefixCacheMatchInfo {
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
