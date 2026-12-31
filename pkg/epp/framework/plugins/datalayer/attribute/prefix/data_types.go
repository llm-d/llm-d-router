/*
Copyright 2025 The Kubernetes Authors.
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

package prefix

import (
	"encoding/binary"
	"maps"
	"math"
	"slices"
	"sync/atomic"

	"github.com/cespare/xxhash/v2"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	approxprefixconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix/constants"
	p2psourceconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/p2psource/constants"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
)

var PrefixCacheMatchInfoDataKey = plugin.NewDataKey("PrefixCacheMatchInfoDataKey", approxprefixconstants.ApproxPrefixCachePluginType)

// PromptBlockHashesDataKey identifies the opaque, producer-tagged block-hash
// chain published on the request attribute store by a prefix cache producer.
var PromptBlockHashesDataKey = plugin.NewDataKey("PromptBlockHashesDataKey", approxprefixconstants.ApproxPrefixCachePluginType)

// PromptBlockHashes holds the opaque block-hash chain for one request's prompt,
// tagged with the issuing prefix producer's name and block size so readers only
// peek against the producer whose hash domain generated Hashes.
type PromptBlockHashes struct {
	ProducerName    string
	BlockSizeTokens int
	Hashes          []uint64
}

// Clone returns a copy of p with an independent Hashes slice.
func (p PromptBlockHashes) Clone() PromptBlockHashes {
	return PromptBlockHashes{
		ProducerName:    p.ProducerName,
		BlockSizeTokens: p.BlockSizeTokens,
		Hashes:          slices.Clone(p.Hashes),
	}
}

// PrefixCachePeeker reads contiguous prefix residency for a sequence of
// producer-issued block hashes on one endpoint without updating eviction recency
// or emitting hot-path lookup metrics. The ok result is false when the
// underlying index backend does not support non-promoting peek, so callers can
// fall back instead of treating an unsupported backend as a zero hit.
type PrefixCachePeeker interface {
	PeekPrefixMatch(hashes []uint64, endpointID string) (matchedBlocks int, blockSize int, ok bool)
}

// ReadPromptBlockHashes reads the PromptBlockHashes published under key on r.
func ReadPromptBlockHashes(r *fwksched.InferenceRequest, key plugin.DataKey) (PromptBlockHashes, bool) {
	return fwksched.ReadRequestAttribute[PromptBlockHashes](r, key)
}

// PrefixHashSetDataKey carries the cross-replica recent-window of prefix block
// hashes this EPP believes an endpoint holds. Used by approx-prefix-cache-producer
// when a CrossReplicaSyncer is configured.
var PrefixHashSetDataKey = plugin.NewDataKey("PrefixHashSetDataKey", approxprefixconstants.ApproxPrefixCachePluginType)

// PrefixHashSet is a capped recent window of prompt hash sequences for one
// endpoint, published across EPP replicas and union-aggregated before matching.
// Each inner slice is one prompt's block hashes starting at block 0; prompts
// are ordered oldest to newest.
type PrefixHashSet struct {
	Prompts [][]uint64
	// Base is the generation of Prompts[0]. Prompts[i] is at generation Base+i.
	// A retraction element occupies a slot too, so later generations stay put.
	Base uint64
	// drops[i].on means Prompts[i] retracts generation drops[i].gen. Not
	// serialized. Callers must not resize Prompts directly after AppendRetract.
	drops []dropSlot
	// digest caches ContentDigest for the Produce hot path. Not serialized.
	digest       atomic.Uint64
	digestCached atomic.Bool
}

var emptyPromptsDigest = hashPrompts(nil)

// ContentDigest returns a content hash of Prompts. The value is cached on s
// because Prompts are not mutated after the set is published.
func (s *PrefixHashSet) ContentDigest() uint64 {
	if s == nil {
		return 0
	}
	if len(s.Prompts) == 0 {
		return emptyPromptsDigest
	}
	if s.digestCached.Load() {
		return s.digest.Load()
	}
	d := hashPrompts(s.Prompts)
	s.digest.Store(d)
	s.digestCached.Store(true)
	return d
}

// hashPrompts is length-prefixed so adjacent equal hashes from different
// prompt boundaries cannot collide. Values are written through a fixed
// buffer. The digest matches one Write per uint64.
func hashPrompts(prompts [][]uint64) uint64 {
	h := xxhash.New()
	var arr [4096]byte
	n := 0
	write := func(v uint64) {
		if n == len(arr) {
			_, _ = h.Write(arr[:])
			n = 0
		}
		binary.LittleEndian.PutUint64(arr[n:], v)
		n += 8
	}
	write(uint64(len(prompts)))
	for _, p := range prompts {
		write(uint64(len(p)))
		for _, v := range p {
			write(v)
		}
	}
	if n > 0 {
		_, _ = h.Write(arr[:n])
	}
	return h.Sum64()
}

// Clone returns an independent copy of the hash set.
func (s *PrefixHashSet) Clone() fwkdl.Cloneable {
	if s == nil {
		return nil
	}
	out := &PrefixHashSet{Prompts: make([][]uint64, len(s.Prompts)), Base: s.Base, drops: append([]dropSlot(nil), s.drops...)}
	for i, p := range s.Prompts {
		cp := make([]uint64, len(p))
		copy(cp, p)
		out.Prompts[i] = cp
	}
	if s.digestCached.Load() {
		out.digest.Store(s.digest.Load())
		out.digestCached.Store(true)
	}
	return out
}

// ReusablePrefixTokensDataKey identifies the request-wide reusable prefix
// token floor published by a p2p-source-producer instance.
var ReusablePrefixTokensDataKey = plugin.NewDataKey("ReusablePrefixTokensDataKey", p2psourceconstants.P2PSourcePluginType)

// ReusablePrefixTokens is a floor on the prompt tokens every valid destination
// can reuse either from confirmed local cache or by pulling confirmed CPU-tier
// blocks from the sampled source.
type ReusablePrefixTokens int

// P2PSourceDecisionDataKey identifies the decision a p2p-source-producer
// instance reached for the request in PreRequest.
var P2PSourceDecisionDataKey = plugin.NewDataKey("P2PSourceDecisionDataKey", p2psourceconstants.P2PSourcePluginType)

// P2PSourceDecision associates the pull decision with its prefix prediction.
type P2PSourceDecision struct {
	Outcome        string
	EndpointRole   string
	PrefixMatchKey plugin.DataKey
	// PulledTokens is the predicted lead of a requested pull.
	PulledTokens int
}

// SpeculativeTierKey is the CachedBlocksByTier key for speculative index
// entries, which carry no engine-reported device tier.
const SpeculativeTierKey = "speculative"

const (
	tierDataPresent uint8 = 1 << iota
	tierHasGPU
	tierHasCPU
	tierHasSpec
	tierOverflow
)

type PrefixCacheMatchInfo struct {
	// matched prefix length in blocks. For the precise prefix cache this is the
	// device-tier-weighted longest-prefix score (e.g. RAM-tier blocks count as
	// less than 1.0), suitable for relative endpoint ranking.
	matchBlocks int
	// total length in blocks
	totalBlocks int
	// block length in tokens
	blockSizeTokens int
	// unweighted count of contiguous cached prefix blocks on the endpoint.
	// Unlike matchBlocks this is the literal number of cached blocks regardless
	// of device tier, so consumers that convert blocks to a token count (e.g.
	// the prefix-based PD decider) get an accurate cached-token figure rather
	// than a tier-attenuated one. Defaults to matchBlocks when not set.
	cachedBlockCount int
	cachedTokens     int
	// unweighted count of contiguous cached prefix blocks confirmed by the
	// engine. Speculative index entries are excluded, while confirmed blocks
	// can move between device tiers across the prefix. Defaults to
	// cachedBlockCount when not set.
	confirmedCachedBlockCount int
	// Inline counts for the standard device tiers avoid a per-endpoint map
	// allocation in Clone(). Custom tier names or counts outside int32 range
	// overflow into cachedBlocksByTier.
	gpuBlocks          int32
	cpuBlocks          int32
	specBlocks         int32
	tierMask           uint8
	hasMM              bool
	hasCachedTokens    bool
	cachedBlocksByTier map[string]int
	// optional multimodal block-match attribution
	mmVal MMMatchInfo
}

type MMMatchInfo struct {
	MatchBlocks int
	// MatchTokens is the MM feature tokens inside the matched prefix: each
	// feature counts the overlap of its token span with the matched prefix,
	// so a feature that starts or ends mid-block contributes only the tokens
	// it holds.
	MatchTokens int
}

func NewPrefixCacheMatchInfo(matchBlocks, totalBlocks, blockSizeTokens int) *PrefixCacheMatchInfo {
	return &PrefixCacheMatchInfo{
		matchBlocks:               matchBlocks,
		totalBlocks:               totalBlocks,
		blockSizeTokens:           blockSizeTokens,
		cachedBlockCount:          matchBlocks,
		confirmedCachedBlockCount: matchBlocks,
	}
}

// Reset replaces all fields of p with a fresh match info and clears any tier
// counts and multimodal attribution. Callers passing p to AttributeMap.Put
// (which clones before storing) can reuse one scratch struct across endpoints.
func (p *PrefixCacheMatchInfo) Reset(matchBlocks, totalBlocks, blockSizeTokens int) *PrefixCacheMatchInfo {
	*p = PrefixCacheMatchInfo{
		matchBlocks:               matchBlocks,
		totalBlocks:               totalBlocks,
		blockSizeTokens:           blockSizeTokens,
		cachedBlockCount:          matchBlocks,
		confirmedCachedBlockCount: matchBlocks,
	}
	return p
}

// WithCachedBlockCount sets the unweighted contiguous cached-block count and
// returns the receiver for chaining.
func (p *PrefixCacheMatchInfo) WithCachedBlockCount(cachedBlockCount int) *PrefixCacheMatchInfo {
	p.cachedBlockCount = cachedBlockCount
	p.confirmedCachedBlockCount = cachedBlockCount
	return p
}

// WithMM attaches MM tracking. Call only for requests that carry MM content
// (MatchBlocks may be 0 on a miss); leave unset for text-only so MM() stays nil
// and consumers can tell "no MM" from "MM, zero match".
func (p *PrefixCacheMatchInfo) WithMM(mm MMMatchInfo) *PrefixCacheMatchInfo {
	p.hasMM = true
	p.mmVal = mm
	return p
}

func (p *PrefixCacheMatchInfo) MatchBlocks() int     { return p.matchBlocks }
func (p *PrefixCacheMatchInfo) TotalBlocks() int     { return p.totalBlocks }
func (p *PrefixCacheMatchInfo) BlockSizeTokens() int { return p.blockSizeTokens }

func (p *PrefixCacheMatchInfo) MM() *MMMatchInfo {
	if !p.hasMM {
		return nil
	}
	return &p.mmVal
}

// CachedBlockCount returns the unweighted count of contiguous cached prefix
// blocks on the endpoint.
func (p *PrefixCacheMatchInfo) CachedBlockCount() int {
	return p.cachedBlockCount
}

// WithCachedTokens sets the producer's token estimate across all prompts.
func (p *PrefixCacheMatchInfo) WithCachedTokens(tokens int) *PrefixCacheMatchInfo {
	p.cachedTokens = tokens
	p.hasCachedTokens = true
	return p
}

// HasCachedTokens reports whether the producer supplied a token estimate, including zero.
func (p *PrefixCacheMatchInfo) HasCachedTokens() bool { return p.hasCachedTokens }

// CachedTokens returns the producer's estimate, or the unweighted block count
// in tokens when the producer supplies only block counts.
func (p *PrefixCacheMatchInfo) CachedTokens() int {
	if p.hasCachedTokens {
		return p.cachedTokens
	}
	return p.cachedBlockCount * p.blockSizeTokens
}

// WithConfirmedCachedBlockCount sets the unweighted contiguous count of
// confirmed, non-speculative cached blocks and returns the receiver for
// chaining.
func (p *PrefixCacheMatchInfo) WithConfirmedCachedBlockCount(confirmedCachedBlockCount int) *PrefixCacheMatchInfo {
	p.confirmedCachedBlockCount = confirmedCachedBlockCount
	return p
}

// ConfirmedCachedBlockCount returns the unweighted contiguous count of
// confirmed, non-speculative cached blocks on the endpoint.
func (p *PrefixCacheMatchInfo) ConfirmedCachedBlockCount() int {
	return p.confirmedCachedBlockCount
}

// WithCachedBlocksByTier sets the per-device-tier contiguous cached-block
// counts and returns the receiver for chaining. Takes ownership of the map;
// the caller must not mutate it after the call.
func (p *PrefixCacheMatchInfo) WithCachedBlocksByTier(cachedBlocksByTier map[string]int) *PrefixCacheMatchInfo {
	p.gpuBlocks = 0
	p.cpuBlocks = 0
	p.specBlocks = 0
	p.tierMask = 0
	p.cachedBlocksByTier = nil
	if cachedBlocksByTier == nil {
		return p
	}
	mask := tierDataPresent
	var gpu, cpu, spec int32
	for tier, count := range cachedBlocksByTier {
		if count < math.MinInt32 || count > math.MaxInt32 {
			p.tierMask = tierDataPresent | tierOverflow
			p.cachedBlocksByTier = cachedBlocksByTier
			return p
		}
		switch tier {
		case kvcache.GPUTier:
			mask |= tierHasGPU
			gpu = int32(count) // #nosec G115 -- bounds checked against math.MinInt32..math.MaxInt32 above.
		case kvcache.CPUTier:
			mask |= tierHasCPU
			cpu = int32(count) // #nosec G115 -- bounds checked against math.MinInt32..math.MaxInt32 above.
		case kvcache.SpeculativeTier:
			mask |= tierHasSpec
			spec = int32(count) // #nosec G115 -- bounds checked against math.MinInt32..math.MaxInt32 above.
		default:
			p.tierMask = tierDataPresent | tierOverflow
			p.cachedBlocksByTier = cachedBlocksByTier
			return p
		}
	}
	p.tierMask = mask
	p.gpuBlocks = gpu
	p.cpuBlocks = cpu
	p.specBlocks = spec
	return p
}

// HasTierData reports whether the producer supplied per-device-tier block
// counts, distinguishing empty tier data from absent tier data without
// allocating a map.
func (p *PrefixCacheMatchInfo) HasTierData() bool {
	return p.tierMask&tierDataPresent != 0
}

// RangeCachedBlocksByTier calls fn for each device tier present on p without
// allocating a map for standard tiers.
func (p *PrefixCacheMatchInfo) RangeCachedBlocksByTier(fn func(tier string, blocks int)) {
	if p.tierMask&tierDataPresent == 0 {
		return
	}
	if p.tierMask&tierOverflow != 0 {
		for tier, count := range p.cachedBlocksByTier {
			fn(tier, count)
		}
		return
	}
	if p.tierMask&tierHasGPU != 0 {
		fn(kvcache.GPUTier, int(p.gpuBlocks))
	}
	if p.tierMask&tierHasCPU != 0 {
		fn(kvcache.CPUTier, int(p.cpuBlocks))
	}
	if p.tierMask&tierHasSpec != 0 {
		fn(kvcache.SpeculativeTier, int(p.specBlocks))
	}
}

// CachedBlocksForTier returns the contiguous cached-block count for tier and
// reports whether the tier is present. Standard tiers are read inline without
// allocating a map.
func (p *PrefixCacheMatchInfo) CachedBlocksForTier(tier string) (int, bool) {
	if p.tierMask&tierDataPresent == 0 {
		return 0, false
	}
	if p.tierMask&tierOverflow != 0 {
		v, ok := p.cachedBlocksByTier[tier]
		return v, ok
	}
	switch tier {
	case kvcache.GPUTier:
		if p.tierMask&tierHasGPU != 0 {
			return int(p.gpuBlocks), true
		}
	case kvcache.CPUTier:
		if p.tierMask&tierHasCPU != 0 {
			return int(p.cpuBlocks), true
		}
	case kvcache.SpeculativeTier:
		if p.tierMask&tierHasSpec != 0 {
			return int(p.specBlocks), true
		}
	}
	return 0, false
}

// CachedBlocksByTier returns, per device tier, the unweighted count of
// contiguous cached prefix blocks the endpoint holds in that tier. Nil means
// the producer supplies no tier data. Callers must not mutate the map.
// This method allocates a map when tier counts are stored inline. Hot-path
// callers should use CachedBlocksForTier or RangeCachedBlocksByTier.
func (p *PrefixCacheMatchInfo) CachedBlocksByTier() map[string]int {
	if p.tierMask&tierDataPresent == 0 {
		return nil
	}
	if p.tierMask&tierOverflow != 0 {
		return p.cachedBlocksByTier
	}
	n := 0
	if p.tierMask&tierHasGPU != 0 {
		n++
	}
	if p.tierMask&tierHasCPU != 0 {
		n++
	}
	if p.tierMask&tierHasSpec != 0 {
		n++
	}
	out := make(map[string]int, n)
	if p.tierMask&tierHasGPU != 0 {
		out[kvcache.GPUTier] = int(p.gpuBlocks)
	}
	if p.tierMask&tierHasCPU != 0 {
		out[kvcache.CPUTier] = int(p.cpuBlocks)
	}
	if p.tierMask&tierHasSpec != 0 {
		out[kvcache.SpeculativeTier] = int(p.specBlocks)
	}
	return out
}

// PeekAttribute reads key from endpoint without cloning when endpoint (or the
// endpoint wrapped inside a ScoredEndpoint) supports Peek, falling back to Get
// otherwise. Callers must not mutate the returned value.
func PeekAttribute(endpoint fwksched.Endpoint, key plugin.DataKey) (fwkdl.Cloneable, bool) {
	if endpoint == nil {
		return nil, false
	}
	if se, ok := endpoint.(*fwksched.ScoredEndpoint); ok && se != nil && se.Endpoint != nil {
		endpoint = se.Endpoint
	}
	type peeker interface {
		Peek(plugin.DataKey) (fwkdl.Cloneable, bool)
	}
	if pk, ok := endpoint.(peeker); ok {
		return pk.Peek(key)
	}
	return endpoint.Get(key)
}

func (p *PrefixCacheMatchInfo) Clone() fwkdl.Cloneable {
	if p == nil {
		return nil
	}
	clone := *p
	if p.cachedBlocksByTier != nil {
		clone.cachedBlocksByTier = maps.Clone(p.cachedBlocksByTier)
	}
	return &clone
}
