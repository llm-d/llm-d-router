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
	"testing"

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

func TestMergeTierSource(t *testing.T) {
	base := func() *attrprefix.PrefixCacheMatchInfo {
		return attrprefix.NewPrefixCacheMatchInfo(3, 100, 16).
			WithCachedBlockCount(4).
			WithCachedBlocksByTier(map[string]int{"gpu": 4, "cpu": 90})
	}
	// the source has less in cpu than the producer: the larger value stays
	got := mergeTierSource(base(), map[string]int{"cpu": 512, "shared_storage": 1024})
	tiers := got.CachedBlocksByTier()
	if tiers["gpu"] != 4 || tiers["cpu"] != 90 || tiers["shared_storage"] != 64 {
		t.Errorf("tiers = %v, want gpu 4, cpu 90 (kept), shared_storage 64", tiers)
	}
	// the source has more in cpu than the producer: the value increases
	if tiers := mergeTierSource(base(), map[string]int{"cpu": 16 * 95}).CachedBlocksByTier(); tiers["cpu"] != 95 {
		t.Errorf("cpu = %d, want 95", tiers["cpu"])
	}
	// a value 0 of the source does not erase the value of the producer
	if tiers := mergeTierSource(base(), map[string]int{"cpu": 0}).CachedBlocksByTier(); tiers["cpu"] != 90 {
		t.Errorf("cpu = %d after a value 0 of the source, want 90", tiers["cpu"])
	}
	if got.CachedBlockCount() != 64 || got.ConfirmedCachedBlockCount() != 64 {
		t.Errorf("cached = %d, confirmed = %d, want 64", got.CachedBlockCount(), got.ConfirmedCachedBlockCount())
	}
	if got.MatchBlocks() != 3 || got.TotalBlocks() != 100 || got.BlockSizeTokens() != 16 {
		t.Errorf("match %d total %d size %d changed", got.MatchBlocks(), got.TotalBlocks(), got.BlockSizeTokens())
	}

	// a prefix longer than the prompt is cut at the prompt
	if tiers := mergeTierSource(base(), map[string]int{"cpu": 16 * 500}).CachedBlocksByTier(); tiers["cpu"] != 100 {
		t.Errorf("cpu = %d, want 100", tiers["cpu"])
	}
	// tokens that do not fill a block give no block and no tier
	if tiers := mergeTierSource(base(), map[string]int{"object_store": 15}).CachedBlocksByTier(); len(tiers) != 2 {
		t.Errorf("tiers = %v, want no object_store tier", tiers)
	}
	// no data from the source: nothing changes
	b := base()
	if mergeTierSource(b, nil) != b {
		t.Error("a nil source map made a new info")
	}
	// the map of the input is not changed
	in := base()
	mergeTierSource(in, map[string]int{"cpu": 16 * 95})
	if in.CachedBlocksByTier()["cpu"] != 90 {
		t.Error("merge changed the input map")
	}
}
