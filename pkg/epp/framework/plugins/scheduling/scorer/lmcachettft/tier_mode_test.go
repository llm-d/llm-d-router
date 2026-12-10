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
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"k8s.io/apimachinery/pkg/types"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrlmcache "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/lmcache"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	attrtopology "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/topology"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/hash"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/preciseprefixcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
)

func tierConfig() Config {
	return Config{
		Mode: ModeTTFT, PrefixMatchInfoProducerName: "pp",
		KVBytesPerToken: 147456, PrefillTokensPerSec: 19000,
		BandwidthBytesPerSec: map[string]float64{"cpu": 17e9, "shared_storage": 4.5e9},
	}
}

func newTierScorer(t *testing.T) *Scorer {
	t.Helper()
	s, err := NewTier(t.Context(), "tier", tierConfig(), nil)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func TestTierScorerTypeAndDependencies(t *testing.T) {
	s := newTierScorer(t)
	if s.TypedName().Type != TierPluginType {
		t.Errorf("type = %q", s.TypedName().Type)
	}
	c := s.Consumes()
	if _, ok := c.Required[s.prefixDK]; !ok || len(c.Required) != 1 {
		t.Errorf("required = %v, want only the prefix attribute", c.Required)
	}
	if _, ok := c.Required[s.residencyDK]; ok {
		t.Error("the tier scorer requires the residency attribute")
	}
	if _, err := NewTier(t.Context(), "x", Config{KVBytesPerToken: 1, PrefillTokensPerSec: 1, PrefixMatchInfoProducerName: "pp"}, nil); err == nil {
		t.Error("no bandwidth: want an error")
	}
	cfg := tierConfig()
	cfg.PrefixMatchInfoProducerName = ""
	if _, err := NewTier(t.Context(), "x", cfg, nil); err == nil {
		t.Error("no prefix producer: want an error")
	}
}

func TestSegmentsFromTiers(t *testing.T) {
	s := newTierScorer(t)
	info := func(tiers map[string]int) *attrprefix.PrefixCacheMatchInfo {
		return attrprefix.NewPrefixCacheMatchInfo(0, N/block, block).WithCachedBlocksByTier(tiers)
	}
	cases := []struct {
		name  string
		tiers map[string]int
		gpu   int
		segs  []segment
	}{
		{"nothing", map[string]int{}, 0, nil},
		{"gpu only", map[string]int{"gpu": 64}, 1024, nil},
		{"gpu, then cpu, then storage", map[string]int{"gpu": 16, "cpu": 64, "shared_storage": 256}, 256,
			[]segment{{tier: "cpu", start: 256, end: 1024}, {tier: "shared_storage", start: 1024, end: 4096}}},
		{"the faster tier covers the slower tier", map[string]int{"cpu": 256, "shared_storage": 64}, 0,
			[]segment{{tier: "cpu", start: 0, end: 4096}}},
		{"gpu covers all", map[string]int{"gpu": 512, "cpu": 256, "shared_storage": 512}, 8192, nil},
		{"a tier with no bandwidth is not used", map[string]int{"disk": 512, "cpu": 16}, 0,
			[]segment{{tier: "cpu", start: 0, end: 256}}},
	}
	for _, c := range cases {
		gpu, segs := s.segmentsFromTiers(info(c.tiers))
		if gpu != c.gpu || len(segs) != len(c.segs) {
			t.Errorf("%s: gpu %d segs %+v, want gpu %d segs %+v", c.name, gpu, segs, c.gpu, c.segs)
			continue
		}
		for i := range segs {
			if segs[i] != c.segs[i] {
				t.Errorf("%s: seg %d = %+v, want %+v", c.name, i, segs[i], c.segs[i])
			}
		}
	}
	if gpu, segs := s.segmentsFromTiers(nil); gpu != 0 || segs != nil {
		t.Error("nil info gives segments")
	}
}

// The tier mode gives the same estimate as the chunk mode for a prefix that
// does not change tier in the middle.
func TestTierEstimateEqualsChunkEstimate(t *testing.T) {
	old := newScorer(t, ModeTTFT)
	s := newTierScorer(t)
	cases := []struct {
		name   string
		chunks []string
		tiers  map[string]int
	}{
		{"all in L1", tiers("l1"), map[string]int{"cpu": N / block}},
		{"all in L2", tiers("l2"), map[string]int{"shared_storage": N / block}},
		{"L1 then L2", append(append([]string{}, tiers("l1")[:8]...), tiers("l2")[:16]...),
			map[string]int{"cpu": 8 * chunk / block, "shared_storage": 24 * chunk / block}},
	}
	for _, c := range cases {
		res := pod(old, podSpec{name: "a", tiers: c.chunks})
		v, _ := res.Get(old.residencyDK)
		want := old.estimateFor(v.(*attrlmcache.ResidencyMatchInfo), 0, N, 0, 0, 0, 0)
		gpu, segs := s.segmentsFromTiers(attrprefix.NewPrefixCacheMatchInfo(0, N/block, block).WithCachedBlocksByTier(c.tiers))
		got := s.estimateSegments(segs, false, false, gpu, N, 0, 0, 0, 0)
		if !near(got.fetch, want.fetch) || !near(got.compute, want.compute) || got.loadTokens != want.loadTokens {
			t.Errorf("%s: tier mode fetch %.4f compute %.4f load %d; chunk mode fetch %.4f compute %.4f load %d",
				c.name, got.fetch, got.compute, got.loadTokens, want.fetch, want.compute, want.loadTokens)
		}
	}
}

func tierPod(s *Scorer, name, node string, tiers map[string]int) fwksched.Endpoint {
	ep := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "ns", Name: name}, Address: "10.0.0.1"}, &fwkdl.Metrics{}, nil)
	ep.Put(s.prefixDK, attrprefix.NewPrefixCacheMatchInfo(0, N/block, block).WithCachedBlocksByTier(tiers))
	ep.Put(attrtopology.TopologyAttributeKey, &attrtopology.Topology{Hostname: node})
	return ep
}

func TestTierScoreRanksByTier(t *testing.T) {
	s := newTierScorer(t)
	full := N / block
	gpu := tierPod(s, "gpu", "n1", map[string]int{"gpu": full})
	cpu := tierPod(s, "cpu", "n2", map[string]int{"cpu": full})
	disk := tierPod(s, "disk", "n3", map[string]int{"shared_storage": full})
	cold := tierPod(s, "cold", "n4", map[string]int{})
	sc := s.Score(t.Context(), &fwksched.InferenceRequest{RequestID: "r"}, []fwksched.Endpoint{gpu, cpu, disk, cold})
	if !(sc[gpu] > sc[cpu] && sc[cpu] > sc[disk] && sc[disk] > sc[cold]) {
		t.Errorf("scores gpu %.3f cpu %.3f disk %.3f cold %.3f: want this order", sc[gpu], sc[cpu], sc[disk], sc[cold])
	}
}

// One producer chain, one index: the coordinator snapshot goes into the
// kvblock index of the precise producer, the precise producer publishes the
// LMCache tiers in CachedBlocksByTier, and the tier scorer ranks the pods
// from that attribute only.
func TestSingleIndexEndToEnd(t *testing.T) {
	const model = "/models/qwen"
	toks := make([]uint32, 2048)
	for i := range toks {
		toks[i] = uint32(i + 7)
	}
	h := hash.New(256).ChunkHashes(toks)
	key := func(i int) string {
		return `{"chunk_hash_hex":"` + h[i].Hex() + `","model_name":"` + model + `","kv_rank":16777472,"object_group_id":0,"cache_salt":""}`
	}
	l1 := `{"instance_id":"ns:eng:nodeA","incarnation":1,"tier":"l1","backend":"dram","size_bytes":1,"shared":false}`
	l2 := `{"instance_id":"ns:eng:nodeA","incarnation":1,"tier":"l2","backend":"fs_native","size_bytes":1,"shared":true}`
	// chunks 0..7 (the whole prompt) are in the shared L2; chunks 0..3 are also in L1 of nodeA
	var kb strings.Builder
	kb.WriteString(`{"total":8,"keys":[`)
	for i := range 8 {
		if i > 0 {
			kb.WriteString(",")
		}
		pl := l2
		if i < 4 {
			pl = l1 + "," + l2
		}
		kb.WriteString(`{"key":` + key(i) + `,"placements":[` + pl + `]}`)
	}
	kb.WriteString("]}")
	keys := kb.String()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/directory/keys":
			_, _ = w.Write([]byte(keys))
		case "/instances":
			_, _ = w.Write([]byte(`{"instances":[{"instance_id":"ns:eng:nodeA","ip":"10.1.0.1","metadata":{}},{"instance_id":"ns:eng:nodeB","ip":"10.1.0.2","metadata":{}}]}`))
		default:
			w.WriteHeader(404)
		}
	}))
	defer srv.Close()

	kvCfg := kvevents.DefaultConfig()
	kvCfg.DiscoverPods = false
	ixCfg, err := kvcache.NewDefaultConfig()
	if err != nil {
		t.Fatal(err)
	}
	pp, err := preciseprefixcache.New(t.Context(), "pp", preciseprefixcache.PluginConfig{KVEventsConfig: kvCfg, IndexerConfig: ixCfg})
	if err != nil {
		t.Fatal(err)
	}
	res, err := lmcacheresidency.NewWithHost(t.Context(), "res", lmcacheresidency.Config{
		CoordinatorURL: srv.URL, PollInterval: "0", ModelNames: map[string]string{"qwen": model}, L2Order: []string{"fs_native"},
	}, nil, pp)
	if err != nil {
		t.Fatal(err)
	}
	if err := res.LoadOnce(t.Context()); err != nil {
		t.Fatal(err)
	}
	cfg := tierConfig()
	s, err := NewTier(t.Context(), "tier", cfg, nil)
	if err != nil {
		t.Fatal(err)
	}

	mk := func(name, addr, node string) fwksched.Endpoint {
		ep := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "ns", Name: name}, Address: addr, Port: "8000"}, &fwkdl.Metrics{}, nil)
		if node != "" {
			ep.Put(attrtopology.TopologyAttributeKey, &attrtopology.Topology{Hostname: node})
		}
		return ep
	}
	a1, a2, b1, c1 := mk("a1", "10.0.0.1", "nodeA"), mk("a2", "10.0.0.2", "nodeA"), mk("b1", "10.0.0.3", "nodeB"), mk("c1", "10.0.0.4", "nodeC")
	eps := []fwksched.Endpoint{a1, a2, b1, c1}
	req := &fwksched.InferenceRequest{RequestID: "r1", TargetModel: "qwen",
		Body: &fwkrequest.InferenceRequestBody{TokenizedRequest: fwkrequest.NewTokenizedRequest([][]uint32{toks})}}
	// the residency producer records the server of each endpoint in its own Produce
	if err := res.Produce(t.Context(), req, eps); err != nil {
		t.Fatal(err)
	}
	if err := pp.Produce(t.Context(), req, eps); err != nil {
		t.Fatal(err)
	}
	tiersOf := func(ep fwksched.Endpoint) map[string]int {
		v, ok := ep.Get(s.prefixDK)
		if !ok {
			t.Fatalf("%s has no PrefixCacheMatchInfo", ep.GetMetadata().ID.Name)
		}
		info := v.(*attrprefix.PrefixCacheMatchInfo)
		if info.BlockSizeTokens() != 16 {
			t.Fatalf("block size = %d", info.BlockSizeTokens())
		}
		return info.CachedBlocksByTier()
	}
	for _, ep := range []fwksched.Endpoint{a1, a2} {
		if got := tiersOf(ep); got["cpu"] != 64 || got["shared_storage"] != 128 || got["gpu"] != 0 {
			t.Errorf("%s tiers = %v, want cpu 64, shared_storage 128", ep.GetMetadata().ID.Name, got)
		}
	}
	if got := tiersOf(b1); got["cpu"] != 0 || got["shared_storage"] != 128 {
		t.Errorf("b1 tiers = %v, want cpu 0, shared_storage 128", got)
	}
	if got := tiersOf(c1); got["cpu"] != 0 || got["shared_storage"] != 0 {
		t.Errorf("c1 (node with no server) tiers = %v, want nothing", got)
	}

	sc := s.Score(t.Context(), req, eps)
	if !(sc[a1] > sc[b1] && sc[b1] > sc[c1]) || sc[a1] != sc[a2] {
		t.Errorf("scores a1 %.3f a2 %.3f b1 %.3f c1 %.3f: want a1 = a2 > b1 > c1", sc[a1], sc[a2], sc[b1], sc[c1])
	}
}
