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

package tierttft

import (
	"math"
	"testing"

	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

const (
	promptTokens = 8192
	block        = 16
	kvBytes      = 147456.0
	throughput   = 19000.0
	cpuBW        = 17e9
	sharedBW     = 4.5e9
)

func testConfig() Config {
	return Config{
		PrefixMatchInfoProducerName: "pp",
		KVBytesPerToken:             kvBytes,
		PeakPrefillThroughput:       throughput,
		BandwidthBytesPerSec:        map[string]float64{"cpu": cpuBW, "shared_storage": sharedBW},
	}
}

func newScorer(t *testing.T, change func(*Config)) *Scorer {
	t.Helper()
	cfg := testConfig()
	if change != nil {
		change(&cfg)
	}
	s, err := New(t.Context(), "tier", cfg, nil)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// pod returns an endpoint whose prompt has promptTokens tokens. tiers gives
// the cached prefix of each tier in tokens. A nil load puts no InFlightLoad.
func pod(s *Scorer, name string, tiers map[string]int, load *attrconcurrency.InFlightLoad, m *fwkdl.Metrics) fwksched.Endpoint {
	if m == nil {
		m = &fwkdl.Metrics{}
	}
	ep := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "ns", Name: name}, Address: "10.0.0.1"}, m, nil)
	blocks := make(map[string]int, len(tiers))
	longest := 0
	for tier, tokens := range tiers {
		blocks[tier] = tokens / block
		longest = max(longest, tokens/block)
	}
	ep.Put(s.prefixDK, attrprefix.NewPrefixCacheMatchInfo(longest, promptTokens/block, block).WithCachedBlocksByTier(blocks))
	if load != nil {
		ep.Put(s.loadDK, load)
	}
	return ep
}

func near(got, want float64) bool { return math.Abs(got-want) < 1e-9 }

func TestConfig(t *testing.T) {
	bad := map[string]func(*Config){
		"no prefix producer":   func(c *Config) { c.PrefixMatchInfoProducerName = "" },
		"no kvBytesPerToken":   func(c *Config) { c.KVBytesPerToken = 0 },
		"NaN kvBytesPerToken":  func(c *Config) { c.KVBytesPerToken = math.NaN() },
		"no bandwidth":         func(c *Config) { c.BandwidthBytesPerSec = nil },
		"zero bandwidth":       func(c *Config) { c.BandwidthBytesPerSec["cpu"] = 0 },
		"no throughput":        func(c *Config) { c.PeakPrefillThroughput = 0 },
		"negative maxNumSeqs":  func(c *Config) { c.MaxNumSeqs = -1 },
		"threshold above 1":    func(c *Config) { v := 1.5; c.QueueWaitKVCacheThreshold = &v },
		"negative tieBand":     func(c *Config) { v := -0.1; c.TieBand = &v },
		"negative budget":      func(c *Config) { c.BudgetSeconds = -1 },
		"negative fixed":       func(c *Config) { v := -1.0; c.FixedSeconds = &v },
		"infinite throughput":  func(c *Config) { c.PeakPrefillThroughput = math.Inf(1) },
		"negative kvThreshold": func(c *Config) { v := -0.5; c.QueueWaitKVCacheThreshold = &v },
	}
	for name, change := range bad {
		cfg := testConfig()
		change(&cfg)
		if _, err := New(t.Context(), "x", cfg, nil); err == nil {
			t.Errorf("%s: want an error", name)
		}
	}
	s := newScorer(t, nil)
	if s.TypedName().Type != PluginType || s.TypedName().Name != "tier" {
		t.Errorf("typed name = %v", s.TypedName())
	}
	if s.tieBand != defaultTieBand || s.kvThreshold != defaultQueueWaitKVCacheThreshold {
		t.Errorf("defaults: tieBand %v, kvThreshold %v", s.tieBand, s.kvThreshold)
	}
}

func TestConsumes(t *testing.T) {
	s := newScorer(t, func(c *Config) { c.InFlightLoadProducerName = "load" })
	deps := s.Consumes()
	if _, ok := deps.Required[s.prefixDK]; !ok {
		t.Error("the prefix attribute is not required")
	}
	if _, ok := deps.Required[s.loadDK]; !ok {
		t.Error("the InFlightLoad attribute is not required")
	}
	if len(deps.Required) != 2 || len(deps.Optional) != 1 {
		t.Errorf("required %d, optional %d: want 2 and 1", len(deps.Required), len(deps.Optional))
	}
	off := newScorer(t, func(c *Config) { v := 0.0; c.QueueWaitKVCacheThreshold = &v })
	if len(off.Consumes().Optional) != 0 {
		t.Error("threshold 0: want no optional input")
	}
}

func TestTierOrder(t *testing.T) {
	got := tierOrder(map[string]float64{"gpu": 1e12, "b": 2, "a": 2, "fast": 9})
	want := []string{"fast", "a", "b"}
	if len(got) != len(want) {
		t.Fatalf("order = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("order = %v, want %v", got, want)
		}
	}
}

func TestFetchAndUncached(t *testing.T) {
	s := newScorer(t, nil)
	perCPU, perShared := kvBytes/cpuBW, kvBytes/sharedBW
	cases := []struct {
		name     string
		tiers    map[string]int
		fetch    float64
		uncached int
	}{
		{"nothing cached", nil, 0, promptTokens},
		{"all in gpu", map[string]int{"gpu": promptTokens}, 0, 0},
		{"gpu then cpu then shared", map[string]int{"gpu": 1024, "cpu": 4096, "shared_storage": 6144},
			3072*perCPU + 2048*perShared, promptTokens - 6144},
		{"a slower tier inside a faster one gives nothing", map[string]int{"cpu": 4096, "shared_storage": 2048},
			4096 * perCPU, promptTokens - 4096},
		{"a tier without a bandwidth is uncached", map[string]int{"object_store": promptTokens}, 0, promptTokens},
		{"a prefix longer than the prompt is cut", map[string]int{"cpu": 2 * promptTokens}, promptTokens * perCPU, 0},
	}
	for _, c := range cases {
		ep := pod(s, "p", c.tiers, nil, nil)
		v, _ := ep.Get(s.prefixDK)
		fetch, uncached := s.fetchAndUncached(v.(*attrprefix.PrefixCacheMatchInfo))
		if !near(fetch, c.fetch) || uncached != c.uncached {
			t.Errorf("%s: fetch %v uncached %d, want %v and %d", c.name, fetch, uncached, c.fetch, c.uncached)
		}
	}
	if fetch, uncached := s.fetchAndUncached(nil); fetch != 0 || uncached != 0 {
		t.Errorf("nil info: fetch %v uncached %d", fetch, uncached)
	}
}

// The values are the ones that prefix-cache-affinity-filter gives with
// ttftSource prefillThroughput and ttftEstimate full, in seconds.
func TestLoadSeconds(t *testing.T) {
	const uncached = 1900
	own := uncached / throughput

	s := newScorer(t, nil)
	if got := s.loadSeconds(pod(s, "none", nil, nil, nil), uncached); !near(got, own) {
		t.Errorf("no InFlightLoad: %v, want %v", got, own)
	}
	load := &attrconcurrency.InFlightLoad{Tokens: 38000, Requests: 6, PendingRequests: 4, CompletionsPerSecond: 2}
	if got := s.loadSeconds(pod(s, "busy", nil, load, nil), uncached); !near(got, 2+own) {
		t.Errorf("backlog: %v, want %v", got, 2+own)
	}

	// 6 requests in flight and 4 running slots: 2 requests wait. Their share
	// of the tokens in flight (2 of 4 pending) is left out, and they wait
	// for 2 completions at 2 completions per second.
	slots := newScorer(t, func(c *Config) { c.MaxNumSeqs = 4 })
	if got, want := slots.loadSeconds(pod(slots, "slots", nil, load, nil), uncached), 1+own+1; !near(got, want) {
		t.Errorf("slot queue: %v, want %v", got, want)
	}

	// The waiting queue of the model server counts only at high KV usage.
	low := &fwkdl.Metrics{WaitingQueueSize: 3, KVCacheUsagePercent: 0.5}
	if got := s.loadSeconds(pod(s, "low", nil, load, low), uncached); !near(got, 2+own) {
		t.Errorf("low KV usage: %v, want %v", got, 2+own)
	}
	high := &fwkdl.Metrics{WaitingQueueSize: 3, KVCacheUsagePercent: 0.97}
	if got, want := s.loadSeconds(pod(s, "high", nil, load, high), uncached), 38000*0.25/throughput+own+1.5; !near(got, want) {
		t.Errorf("high KV usage: %v, want %v", got, want)
	}

	// An endpoint that completed nothing gets the minimum rate.
	idle := &attrconcurrency.InFlightLoad{Requests: 5}
	if got, want := slots.loadSeconds(pod(slots, "stuck", nil, idle, nil), 0), 30.0; !near(got, want) {
		t.Errorf("no completions: %v, want %v", got, want)
	}
}

func TestScoreRanksByTier(t *testing.T) {
	s := newScorer(t, nil)
	idle := &attrconcurrency.InFlightLoad{}
	gpu := pod(s, "gpu", map[string]int{"gpu": promptTokens}, idle, nil)
	cpu := pod(s, "cpu", map[string]int{"cpu": promptTokens}, idle, nil)
	shared := pod(s, "shared", map[string]int{"shared_storage": promptTokens}, idle, nil)
	cold := pod(s, "cold", nil, idle, nil)
	sc := s.Score(t.Context(), nil, []fwksched.Endpoint{gpu, cpu, shared, cold})
	if !(sc[gpu] == 1 && sc[gpu] > sc[cpu] && sc[cpu] > sc[shared] && sc[shared] > sc[cold] && sc[cold] > 0) {
		t.Errorf("scores gpu %.4f cpu %.4f shared %.4f cold %.4f: want gpu = 1 > cpu > shared > cold > 0", sc[gpu], sc[cpu], sc[shared], sc[cold])
	}
	// The score of an endpoint is the lowest estimate divided by its own.
	fetchShared := promptTokens * kvBytes / sharedBW
	fetchCPU := promptTokens * kvBytes / cpuBW
	two := s.Score(t.Context(), nil, []fwksched.Endpoint{cpu, shared})
	want := (defaultFixedSeconds + fetchCPU) / (defaultFixedSeconds + fetchShared)
	if !near(two[shared], want) {
		t.Errorf("score of shared = %v, want %v", two[shared], want)
	}
}

func TestScoreLoadAgainstCache(t *testing.T) {
	s := newScorer(t, nil)
	// The cached endpoint has a backlog of 2 s. A full prefill on the idle
	// endpoint takes 8192 / 19000 = 0.43 s, so the idle endpoint wins.
	busy := pod(s, "busy", map[string]int{"gpu": promptTokens}, &attrconcurrency.InFlightLoad{Tokens: 38000, Requests: 4, PendingRequests: 4}, nil)
	idle := pod(s, "idle", nil, &attrconcurrency.InFlightLoad{}, nil)
	sc := s.Score(t.Context(), nil, []fwksched.Endpoint{busy, idle})
	if !(sc[idle] == 1 && sc[busy] < 1) {
		t.Errorf("scores busy %.3f idle %.3f: want idle = 1 > busy", sc[busy], sc[idle])
	}
	// With a small backlog the cached endpoint wins.
	light := pod(s, "light", map[string]int{"gpu": promptTokens}, &attrconcurrency.InFlightLoad{Tokens: 1900, Requests: 1, PendingRequests: 1}, nil)
	sc = s.Score(t.Context(), nil, []fwksched.Endpoint{light, idle})
	if !(sc[light] == 1 && sc[idle] < 1) {
		t.Errorf("scores light %.3f idle %.3f: want light = 1 > idle", sc[light], sc[idle])
	}
}

func TestScoreTieBand(t *testing.T) {
	s := newScorer(t, nil)
	a := pod(s, "a", nil, &attrconcurrency.InFlightLoad{Tokens: 19000}, nil)
	b := pod(s, "b", nil, &attrconcurrency.InFlightLoad{Tokens: 19400}, nil)
	c := pod(s, "c", nil, &attrconcurrency.InFlightLoad{Tokens: 38000}, nil)
	sc := s.Score(t.Context(), nil, []fwksched.Endpoint{a, b, c})
	if sc[a] != 1 || sc[b] != 1 || sc[c] >= 1 {
		t.Errorf("scores a %.3f b %.3f c %.3f: want a = b = 1 > c", sc[a], sc[b], sc[c])
	}
	exact := newScorer(t, func(c *Config) { v := 0.0; c.TieBand = &v })
	sc = exact.Score(t.Context(), nil, []fwksched.Endpoint{a, b})
	if sc[a] != 1 || sc[b] >= 1 {
		t.Errorf("tieBand 0: scores a %.3f b %.3f, want a = 1 > b", sc[a], sc[b])
	}
}

func TestScoreWithoutData(t *testing.T) {
	s := newScorer(t, nil)
	// No endpoint has the prefix attribute: all endpoints get 0.
	bare := func(name string) fwksched.Endpoint {
		return fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "ns", Name: name}}, &fwkdl.Metrics{}, nil)
	}
	x, y := bare("x"), bare("y")
	sc := s.Score(t.Context(), nil, []fwksched.Endpoint{x, y})
	if len(sc) != 2 || sc[x] != 0 || sc[y] != 0 {
		t.Errorf("no prompt length: scores %v, want 0 for each endpoint", sc)
	}
	// With fixedSeconds 0, idle endpoints with a fully cached prompt have
	// an estimate of 0 and each one gets 1.
	s = newScorer(t, func(c *Config) { v := 0.0; c.FixedSeconds = &v })
	p := pod(s, "p", map[string]int{"gpu": promptTokens}, &attrconcurrency.InFlightLoad{}, nil)
	q := pod(s, "q", map[string]int{"gpu": promptTokens}, &attrconcurrency.InFlightLoad{}, nil)
	sc = s.Score(t.Context(), nil, []fwksched.Endpoint{p, q})
	if sc[p] != 1 || sc[q] != 1 {
		t.Errorf("zero estimates: scores %v, want 1 for each endpoint", sc)
	}
	if got := s.Score(t.Context(), nil, nil); len(got) != 0 {
		t.Errorf("no endpoints: scores %v", got)
	}
}
