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

package lmcachettft

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"

	"github.com/prometheus/client_golang/prometheus"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrlmcache "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/lmcache"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	attrtopology "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/topology"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
)

// TierPluginType is the plugin type of the TTFT scorer that reads the cache
// tiers only from PrefixCacheMatchInfo.CachedBlocksByTier. It has no tier
// names in its code: bandwidthBytesPerSec gives one bandwidth for each tier
// name of the attribute. The gpu tier is the cache of the engine and has no
// load time. A tier without a bandwidth counts as uncached.
const TierPluginType = "tier-ttft-scorer"

// TierFactory builds the tier-ttft-scorer from its parameters.
func TierFactory(name string, decoder *json.Decoder, handle plugin.Handle) (plugin.Plugin, error) {
	var cfg Config
	if decoder != nil {
		if err := decoder.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("%s parameters: %w", TierPluginType, err)
		}
	}
	return NewTier(handle.Context(), name, cfg, handle.Metrics())
}

// NewTier builds a tier-ttft-scorer.
func NewTier(ctx context.Context, name string, cfg Config, reg prometheus.Registerer) (*Scorer, error) {
	cfg.tierMode = true
	return New(ctx, name, cfg, reg)
}

// segment is a range of prompt tokens that the engine loads from one tier.
type segment struct {
	tier, backend string
	start, end    int
}

// segmentsFromChunks gives one segment for each cached chunk of a
// ResidencyMatchInfo.
func segmentsFromChunks(res *attrlmcache.ResidencyMatchInfo) []segment {
	segs := make([]segment, len(res.Tiers))
	for i, tier := range res.Tiers {
		segs[i] = segment{tier: tier, backend: res.Backends[i], start: i * res.ChunkSize, end: (i + 1) * res.ChunkSize}
	}
	return segs
}

// tierOrder returns the tiers that have a bandwidth, the fastest first. Tiers
// with the same bandwidth are in the order of their names.
func tierOrder(bandwidth map[string]float64) []string {
	tiers := make([]string, 0, len(bandwidth))
	for tier := range bandwidth {
		if tier != kvcache.GPUTier {
			tiers = append(tiers, tier)
		}
	}
	sort.Slice(tiers, func(i, j int) bool {
		if bandwidth[tiers[i]] != bandwidth[tiers[j]] {
			return bandwidth[tiers[i]] > bandwidth[tiers[j]]
		}
		return tiers[i] < tiers[j]
	})
	return tiers
}

// segmentsFromTiers converts the tier prefixes of a PrefixCacheMatchInfo to
// the GPU prefix and one segment for each slower tier. Each value of
// CachedBlocksByTier is a prefix from the first block. The engine reads a
// token from the fastest tier that has it, so a tier gives the tokens between
// the end of the faster tiers and its own end:
//
//	h_t = max(0, P_t - covered), then covered = max(covered, P_t)
func (s *Scorer) segmentsFromTiers(info *attrprefix.PrefixCacheMatchInfo) (gpuTokens int, segs []segment) {
	if info == nil {
		return 0, nil
	}
	byTier := info.CachedBlocksByTier()
	size := info.BlockSizeTokens()
	gpuTokens = byTier[kvcache.GPUTier] * size
	covered := gpuTokens
	for _, tier := range s.tierOrder {
		end := byTier[tier] * size
		if end > covered {
			segs = append(segs, segment{tier: tier, start: covered, end: end})
			covered = end
		}
	}
	return gpuTokens, segs
}

// nodeOf returns the node of an endpoint: the hostname of its Topology
// attribute, or its node address.
func (s *Scorer) nodeOf(ep fwksched.Endpoint) string {
	if topo, ok := fwkdl.ReadAttribute[*attrtopology.Topology](ep, s.topoKey); ok && topo.Hostname != "" {
		return topo.Hostname
	}
	if md := ep.GetMetadata(); md != nil {
		return md.GetNodeAddress()
	}
	return ""
}
