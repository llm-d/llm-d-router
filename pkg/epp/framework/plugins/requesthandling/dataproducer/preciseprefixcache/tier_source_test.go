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
	"maps"
	"testing"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	attrtopology "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/topology"
)

// The producer declares the Topology attribute as an optional input, with
// the key that it gives to a tier source.
func TestTopologyIsAnOptionalInput(t *testing.T) {
	for name, want := range map[string]string{"": attrtopology.TopologyExtractorType, "topo-a": "topo-a"} {
		wantKey := attrtopology.TopologyAttributeKey.WithNonEmptyProducerName(want)
		p := &Producer{topoKey: attrtopology.TopologyAttributeKey.WithNonEmptyProducerName(name)}
		if got := p.TopologyDataKey(); got != wantKey {
			t.Errorf("topologyProducerName %q: key = %v, want %v", name, got, wantKey)
		}
		deps := p.Consumes()
		if _, ok := deps.Optional[wantKey]; !ok {
			t.Errorf("topologyProducerName %q: Topology is not an optional input: %v", name, deps.Optional)
		}
		if _, ok := deps.Required[wantKey]; ok {
			t.Errorf("topologyProducerName %q: Topology is a required input", name)
		}
	}
}

func TestMergeTierReach(t *testing.T) {
	base := func() *attrprefix.PrefixCacheMatchInfo {
		return attrprefix.NewPrefixCacheMatchInfo(3, 100, 16).
			WithCachedBlockCount(4).
			WithCachedBlocksByTier(map[string]int{"gpu": 4, "cpu": 90})
	}
	// the source has less in cpu than the producer: the larger value stays
	got := mergeTierReach(base(), map[string]int{"cpu": 512, "shared_storage": 1024})
	tiers := got.CachedBlocksByTier()
	if tiers["gpu"] != 4 || tiers["cpu"] != 90 || tiers["shared_storage"] != 64 {
		t.Errorf("tiers = %v, want gpu 4, cpu 90 (kept), shared_storage 64", tiers)
	}
	// the source has more in cpu than the producer: the value increases
	if tiers := mergeTierReach(base(), map[string]int{"cpu": 16 * 95}).CachedBlocksByTier(); tiers["cpu"] != 95 {
		t.Errorf("cpu = %d, want 95", tiers["cpu"])
	}
	// a value 0 of the source does not erase the value of the producer
	if tiers := mergeTierReach(base(), map[string]int{"cpu": 0}).CachedBlocksByTier(); tiers["cpu"] != 90 {
		t.Errorf("cpu = %d after a value 0 of the source, want 90", tiers["cpu"])
	}
	if got.CachedBlockCount() != 64 || got.ConfirmedCachedBlockCount() != 64 {
		t.Errorf("cached = %d, confirmed = %d, want 64", got.CachedBlockCount(), got.ConfirmedCachedBlockCount())
	}
	if got.MatchBlocks() != 3 || got.TotalBlocks() != 100 || got.BlockSizeTokens() != 16 {
		t.Errorf("match %d total %d size %d changed", got.MatchBlocks(), got.TotalBlocks(), got.BlockSizeTokens())
	}

	// a prefix longer than the prompt is cut at the prompt
	if tiers := mergeTierReach(base(), map[string]int{"cpu": 16 * 500}).CachedBlocksByTier(); tiers["cpu"] != 100 {
		t.Errorf("cpu = %d, want 100", tiers["cpu"])
	}
	// tokens that do not fill a block give no block and no tier
	if tiers := mergeTierReach(base(), map[string]int{"object_store": 15}).CachedBlocksByTier(); len(tiers) != 2 {
		t.Errorf("tiers = %v, want no object_store tier", tiers)
	}
	// no data from the source: nothing changes
	b := base()
	if mergeTierReach(b, nil) != b {
		t.Error("a nil source map made a new info")
	}
	// the map of the input is not changed
	in := base()
	mergeTierReach(in, map[string]int{"cpu": 16 * 95})
	if in.CachedBlocksByTier()["cpu"] != 90 {
		t.Error("merge changed the input map")
	}
}

// set makes the placements of one source for one endpoint.
func set(placements ...TierPlacement) *tierPlacementSet {
	s := &tierPlacementSet{byLocation: map[string][]TierPlacement{}}
	for _, pl := range placements {
		s.byLocation[pl.LocationID] = append(s.byLocation[pl.LocationID], pl)
	}
	return s
}

func TestMatchTierPlacements(t *testing.T) {
	// a prompt of 1024 tokens in blocks of 16 tokens, with gpuBlocks on GPU
	info := func(gpuBlocks int) *attrprefix.PrefixCacheMatchInfo {
		i := attrprefix.NewPrefixCacheMatchInfo(0, 64, 16)
		if gpuBlocks > 0 {
			i.WithCachedBlocksByTier(map[string]int{"gpu": gpuBlocks})
		}
		return i
	}
	l1 := func(start, end int) TierPlacement {
		return TierPlacement{LocationID: "l1", Tier: "node_cpu", StartToken: start, EndToken: end}
	}
	shared := func(start, end int) TierPlacement {
		return TierPlacement{LocationID: "shared", Tier: "shared_storage", StartToken: start, EndToken: end}
	}
	order := []string{"l1", "shared"}

	tests := []struct {
		name  string
		gpu   int
		set   *tierPlacementSet
		order []string
		want  map[string]int
	}{
		{name: "the second chunk only, with 272 tokens on GPU: the endpoint reads it",
			gpu: 17, set: set(l1(256, 512)), order: order, want: map[string]int{"node_cpu": 512}},
		{name: "the second chunk only, with nothing on GPU: the first chunk is a gap",
			gpu: 0, set: set(l1(256, 512)), order: order, want: nil},
		{name: "the second chunk only, with 240 tokens on GPU: the GPU prefix does not reach it",
			gpu: 15, set: set(l1(256, 512)), order: order, want: nil},
		{name: "the prefix goes from GPU to L1 to the shared L2",
			gpu: 17, set: set(l1(256, 512), shared(512, 1024)), order: order,
			want: map[string]int{"node_cpu": 512, "shared_storage": 1024}},
		{name: "a chunk in two locations is read from the first location of the read order",
			gpu: 0, set: set(l1(0, 256), shared(0, 512)), order: order,
			want: map[string]int{"node_cpu": 256, "shared_storage": 512}},
		{name: "the read stops at the first gap",
			gpu: 0, set: set(l1(0, 256), shared(512, 768)), order: order, want: map[string]int{"node_cpu": 256}},
		{name: "a location that the endpoint does not read does not count",
			gpu: 0, set: set(l1(0, 256), shared(256, 512)), order: []string{"l1"}, want: map[string]int{"node_cpu": 256}},
		{name: "an endpoint that reads no location gets nothing",
			gpu: 0, set: set(l1(0, 256)), order: nil, want: nil},
		{name: "the whole prompt on GPU: nothing to read",
			gpu: 64, set: set(l1(0, 1024)), order: order, want: nil},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := matchTierPlacements(info(tc.gpu), tc.set, tc.order); !maps.Equal(got, tc.want) {
				t.Errorf("reach = %v, want %v", got, tc.want)
			}
		})
	}

	// the result in blocks: 272 tokens on GPU, then L1 to token 512
	in := info(17)
	out := mergeTierSources(in, datalayer.ID{Name: "a"}, []*tierPlacementSet{{
		readers:    map[datalayer.ID][]string{{Name: "a"}: order},
		byLocation: set(l1(256, 512)).byLocation,
	}})
	if tiers := out.CachedBlocksByTier(); tiers["gpu"] != 17 || tiers["node_cpu"] != 32 {
		t.Errorf("tiers = %v, want gpu 17 and node_cpu 32", tiers)
	}
	// an endpoint that the source does not list is not changed
	if mergeTierSources(in, datalayer.ID{Name: "other"}, []*tierPlacementSet{{
		readers:    map[datalayer.ID][]string{{Name: "a"}: order},
		byLocation: set(l1(256, 512)).byLocation,
	}}) != in {
		t.Error("an endpoint with no reader entry got a new info")
	}
}
