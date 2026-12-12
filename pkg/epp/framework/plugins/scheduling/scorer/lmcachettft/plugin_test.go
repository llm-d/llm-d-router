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
	"testing"
	"time"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrlmcache "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/lmcache"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"k8s.io/apimachinery/pkg/types"
)

const (
	N     = 8192
	chunk = 256
	block = 16
)

// withHardware fills the required hardware values that c leaves unset:
// 147,456 KV bytes per token, prefill at 19,000 tokens/s, L1 at 17 GB/s,
// L2 at 4.5 GB/s and P2P at 10 GB/s.
func withHardware(c Config) Config {
	if c.KVBytesPerToken == 0 {
		c.KVBytesPerToken = 147456
	}
	if c.PrefillTokensPerSec == 0 {
		c.PrefillTokensPerSec = 19000
	}
	bw := map[string]float64{attrlmcache.TierL1: 17e9, attrlmcache.TierL2: 4.5e9, attrlmcache.TierP2P: 10e9}
	for k, v := range c.BandwidthBytesPerSec {
		bw[k] = v
	}
	c.BandwidthBytesPerSec = bw
	return c
}

func newScorer(t *testing.T, mode string) *Scorer {
	t.Helper()
	s, err := New(t.Context(), "ttft", withHardware(Config{Mode: mode, ResidencyProducerName: "res", PrefixMatchInfoProducerName: "pp"}), nil)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

type podSpec struct {
	name      string
	gpu       int      // GPU prefix tokens
	tiers     []string // LMCache prefix, per chunk
	waiting   int
	unknown   bool
	noData    bool
	noRes     bool
	incompl   bool
	promptTk  int
	retrieves int // retrieves the pod's LMCache server reports in flight
}

func pod(s *Scorer, p podSpec) fwksched.Endpoint {
	ep := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "ns", Name: p.name}, Address: "10.0.0.1"}, &fwkdl.Metrics{WaitingQueueSize: p.waiting}, nil)
	n := p.promptTk
	if n == 0 {
		n = N
	}
	if !p.noRes {
		backends := make([]string, len(p.tiers))
		info := &attrlmcache.ResidencyMatchInfo{Server: "srv-" + p.name, Tiers: p.tiers, Backends: backends, ChunkSize: chunk, TotalChunks: n / chunk, PromptTokens: n, Unknown: p.unknown, NoData: p.noData, Incomplete: p.incompl, TiersByCount: map[string]int{}, ServerRetrieves: p.retrieves}
		ep.Put(s.residencyDK, info)
	}
	ep.Put(s.prefixDK, attrprefix.NewPrefixCacheMatchInfo(p.gpu/block, n/block, block).WithCachedBlocksByTier(map[string]int{"gpu": p.gpu / block}))
	return ep
}

// addInflight records a streaming request on ep with the given load.
func addInflight(t *inflightTable, req, ep, node string, tokens int, compute, fetch float64, now, until time.Time) {
	t.put(req, inflightEntry{endpoint: ep, node: node, tokens: tokens, compute: compute, fetch: fetch, stream: true, at: now, until: until})
}

// tiers returns a full prefix of N tokens on one tier.
func tiers(tier string) []string {
	out := make([]string, N/chunk)
	for i := range out {
		out[i] = tier
	}
	return out
}

func TestEstimateTierCosts(t *testing.T) {
	s := newScorer(t, ModeTTFT)
	cases := []struct {
		name string
		p    podSpec
		want float64 // seconds, approximate
	}{
		{"gpu", podSpec{gpu: N}, 0},
		{"l1", podSpec{tiers: tiers(attrlmcache.TierL1)}, 8192 * 147456 / 17e9},
		{"l2", podSpec{tiers: tiers(attrlmcache.TierL2)}, 8192 * 147456 / 4.5e9},
		{"recompute", podSpec{}, 8192 / 19000.0},
		{"half gpu half l1", podSpec{gpu: N / 2, tiers: tiers(attrlmcache.TierL1)}, 4096 * 147456 / 17e9},
		{"unknown server with gpu prefix", podSpec{gpu: N / 2, tiers: tiers(attrlmcache.TierL1), unknown: true}, 4096 / 19000.0},
	}
	for _, c := range cases {
		ep := pod(s, c.p)
		var res *attrlmcache.ResidencyMatchInfo
		if v, ok := ep.Get(s.residencyDK); ok {
			res = v.(*attrlmcache.ResidencyMatchInfo)
		}
		e := s.estimateFor(res, c.p.gpu, N, 0, 0, 0, 0)
		if d := e.service - c.want; d > 1e-3 || d < -1e-3 {
			t.Errorf("%s: service %.4f, want %.4f (%+v)", c.name, e.service, c.want, e)
		}
		if d := e.ttft - (s.cfg.FixedSeconds + c.want); d > 1e-3 || d < -1e-3 {
			t.Errorf("%s: ttft %.4f must be the fixed cost plus the service", c.name, e.ttft)
		}
	}
}

func TestEngineLoadsTheWholeCachedPrefix(t *testing.T) {
	s := newScorer(t, ModeTTFT)
	s.cfg.BandwidthBytesPerSec[attrlmcache.TierL2] = 2e9 // a chunk from here costs 18.9 ms, recompute 13.5 ms: the engine still loads it
	res := &attrlmcache.ResidencyMatchInfo{Tiers: tiers(attrlmcache.TierL2), Backends: make([]string, N/chunk), ChunkSize: chunk, PromptTokens: N}
	e := s.estimateFor(res, 0, N, 0, 0, 0, 0)
	if want := N * 147456 / 2e9; e.loadTokens != N || e.uncached != 0 || e.fetch < want-1e-3 || e.fetch > want+1e-3 {
		t.Fatalf("the whole L2 prefix is loaded and charged: %+v", e)
	}
	// a GPU prefix ending inside a chunk: only the part past it is charged
	e = s.estimateFor(res, 100, N, 0, 0, 0, 0)
	if want := (N - 100) * 147456 / 2e9; e.loadTokens != N || e.fetch < want-1e-3 || e.fetch > want+1e-3 {
		t.Fatalf("the straddling chunk is charged past the GPU prefix: %+v", e)
	}
}

func TestQueueWaitFlipsTheChoiceOnlyInTTFTMode(t *testing.T) {
	for _, mode := range []string{ModeTTFT, ModeFetchOnly} {
		s := newScorer(t, mode)
		gpu := pod(s, podSpec{name: "gpu", gpu: N})
		l1 := pod(s, podSpec{name: "l1", tiers: tiers(attrlmcache.TierL1)})
		now := s.now()
		addInflight(s.inflight, "other", endpointID(gpu), "srv-gpu", 20000, 1.05, 0, now, now.Add(time.Minute)) // 1.05 s of prefill queued on the GPU pod
		scores := s.Score(t.Context(), &fwksched.InferenceRequest{RequestID: "r"}, []fwksched.Endpoint{gpu, l1})
		if mode == ModeTTFT && !(scores[l1] == 1 && scores[gpu] < 0.2) {
			t.Fatalf("ttft mode: the queued GPU pod must lose: %v", scores)
		}
		if mode == ModeFetchOnly && !(scores[gpu] == 1 && scores[l1] < 1) {
			t.Fatalf("fetch-only mode ignores the queue: %v", scores)
		}
	}
}

func TestWaitingQueueFromMetricsIsTheFloor(t *testing.T) {
	s := newScorer(t, ModeTTFT)
	s.cfg.MeanComputeSeconds = 0.21
	s.meanCmp = 0.21
	busy := pod(s, podSpec{name: "busy", gpu: N, waiting: 5})               // 5 x 0.21 = 1.05 s
	idle := pod(s, podSpec{name: "idle", tiers: tiers(attrlmcache.TierL2)}) // 0.27 s
	scores := s.Score(t.Context(), &fwksched.InferenceRequest{RequestID: "r"}, []fwksched.Endpoint{busy, idle})
	if scores[idle] != 1 || scores[busy] >= 1 {
		t.Fatalf("num_requests_waiting must count as queue wait: %v", scores)
	}
}

func TestNoResidencyDataRanksByTheGPUPrefix(t *testing.T) {
	s := newScorer(t, ModeTTFT)
	// no snapshot and no stream yet: the GPU prefix and the queue still rank
	a := pod(s, podSpec{name: "a", noData: true, gpu: N})
	b := pod(s, podSpec{name: "b", noData: true})
	scores := s.Score(t.Context(), &fwksched.InferenceRequest{RequestID: "r"}, []fwksched.Endpoint{a, b})
	if scores[a] != 1 || !(scores[b] > 0 && scores[b] < 1) {
		t.Fatalf("without residency data the pod with the GPU prefix must win: %v", scores)
	}
	// the LMCache tiers of a pod are not counted while there is no data
	c := pod(s, podSpec{name: "c", noData: true, tiers: tiers(attrlmcache.TierL1)})
	d := pod(s, podSpec{name: "d", noData: true})
	scores = s.Score(t.Context(), &fwksched.InferenceRequest{RequestID: "r"}, []fwksched.Endpoint{c, d})
	if scores[c] != scores[d] {
		t.Fatalf("without residency data no LMCache chunk counts: %v", scores)
	}
	// no residency attribute at all: the same rule
	e := pod(s, podSpec{name: "e", noRes: true, gpu: N})
	f := pod(s, podSpec{name: "f", noRes: true})
	scores = s.Score(t.Context(), &fwksched.InferenceRequest{RequestID: "r"}, []fwksched.Endpoint{e, f})
	if scores[e] != 1 || !(scores[f] > 0 && scores[f] < 1) {
		t.Fatalf("without a residency attribute the pod with the GPU prefix must win: %v", scores)
	}
}

func TestNeutralWithoutAPromptLength(t *testing.T) {
	s := newScorer(t, ModeTTFT)
	mk := func(name string) fwksched.Endpoint {
		ep := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "ns", Name: name}, Address: "10.0.0.1"}, &fwkdl.Metrics{}, nil)
		ep.Put(s.residencyDK, &attrlmcache.ResidencyMatchInfo{Server: "srv-" + name, NoData: true, TiersByCount: map[string]int{}})
		return ep
	}
	a, b := mk("a"), mk("b")
	scores := s.Score(t.Context(), &fwksched.InferenceRequest{RequestID: "r"}, []fwksched.Endpoint{a, b})
	if scores[a] != 0 || scores[b] != 0 {
		t.Fatalf("no prompt length must give equal (zero) scores: %v", scores)
	}
}

func TestOverBudgetKeepsTheScores(t *testing.T) {
	s := newScorer(t, ModeTTFT)
	calls := 0
	base := time.Unix(0, 0)
	s.now = func() time.Time { calls++; return base.Add(time.Duration(calls) * 2 * time.Millisecond) }
	a := pod(s, podSpec{name: "a", gpu: N})
	b := pod(s, podSpec{name: "b"})
	scores := s.Score(t.Context(), &fwksched.InferenceRequest{RequestID: "r"}, []fwksched.Endpoint{a, b})
	if scores[a] != 1 || !(scores[b] > 0 && scores[b] < 1) {
		t.Fatalf("over budget keeps the computed scores (the time is spent): %v", scores)
	}
}

func TestTieBandAndRanking(t *testing.T) {
	s := newScorer(t, ModeTTFT)
	a := pod(s, podSpec{name: "a", tiers: tiers(attrlmcache.TierL1)})
	b := pod(s, podSpec{name: "b", tiers: tiers(attrlmcache.TierL1)}) // same TTFT
	c := pod(s, podSpec{name: "c", tiers: tiers(attrlmcache.TierL2)})
	d := pod(s, podSpec{name: "d"})
	scores := s.Score(t.Context(), &fwksched.InferenceRequest{RequestID: "r"}, []fwksched.Endpoint{a, b, c, d})
	if scores[a] != 1 || scores[b] != 1 {
		t.Fatalf("equal pods must both score 1: %v", scores)
	}
	if !(scores[c] < 1 && scores[c] > scores[d] && scores[d] > 0) {
		t.Fatalf("ranking L1 > L2 > recompute: %v", scores)
	}
	if want := (0.03 + 8192*147456/17e9) / (0.03 + 8192/19000.0); scores[d] < want-0.01 || scores[d] > want+0.01 {
		t.Fatalf("score is min TTFT / TTFT with the fixed cost: got %.3f want %.3f", scores[d], want)
	}
	// a few milliseconds of difference must not become a near-total score gap
	e := pod(s, podSpec{name: "e", gpu: N - 16})
	f := pod(s, podSpec{name: "f", gpu: N - 256})
	scores = s.Score(t.Context(), &fwksched.InferenceRequest{RequestID: "r2"}, []fwksched.Endpoint{e, f})
	if scores[e] != 1 || scores[f] < 0.5 {
		t.Fatalf("16 vs 256 uncached tokens: %v", scores)
	}
}

func TestInflightLifecycle(t *testing.T) {
	s := newScorer(t, ModeTTFT)
	a := pod(s, podSpec{name: "a", gpu: N / 2})
	req := &fwksched.InferenceRequest{RequestID: "r1"}
	s.Score(t.Context(), req, []fwksched.Endpoint{a})
	res := &fwksched.SchedulingResult{PrimaryProfileName: "default", ProfileResults: map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{a}}}}
	if err := s.PreRequest(t.Context(), req, res); err != nil {
		t.Fatal(err)
	}
	service := float64(N/2) / 19000
	if got := s.inflight.load(endpointID(a), s.now()); got.Tokens != N/2 || got.Compute < service-1e-6 || got.Compute > service+1e-6 || got.Fetch != 0 {
		t.Fatalf("in-flight load = %+v, want %d tokens and %.4f s of compute", got, N/2, service)
	}
	if m := s.meanCompute(); m < service-1e-6 || m > service+1e-6 {
		t.Fatalf("mean compute must learn from decisions: %v", m)
	}
	if len(s.pending) != 0 {
		t.Fatal("PreRequest must consume the pending estimate")
	}
	s.ResponseHeader(t.Context(), req, nil, nil)
	if got := s.inflight.load(endpointID(a), s.now()); got.Tokens != N/2 {
		t.Fatalf("response headers arrive at admission and must not clear the entry, got %+v", got)
	}
	s.ResponseBody(t.Context(), req, &fwkrh.Response{StartOfStream: true}, nil)
	if got := s.inflight.load(endpointID(a), s.now()); got.Tokens != 0 || got.Compute != 0 || got.Count != 1 || got.Decoding != 1 {
		t.Fatalf("first body chunk must end the prefill phase and keep the request, got %+v", got)
	}
	s.ResponseBody(t.Context(), req, &fwkrh.Response{}, nil)
	if got := s.inflight.load(endpointID(a), s.now()); got.Count != 1 {
		t.Fatalf("a request that decodes must stay counted, got %+v", got)
	}
	s.ResponseBody(t.Context(), req, &fwkrh.Response{EndOfStream: true}, nil)
	if got := s.inflight.load(endpointID(a), s.now()); got.Count != 0 || len(s.inflight.byReq) != 0 {
		t.Fatalf("last body chunk must remove the request, got %+v", got)
	}
	// a non-streaming request counts for its service time, then stops
	req2 := &fwksched.InferenceRequest{RequestID: "r2", Body: &fwkrequest.InferenceRequestBody{Stream: false}}
	s.Score(t.Context(), req2, []fwksched.Endpoint{a})
	t0 := s.now()
	_ = s.PreRequest(t.Context(), req2, res)
	if got := s.inflight.load(endpointID(a), t0); got.Tokens != N/2 {
		t.Fatalf("non-streaming request must count at first: %+v", got)
	}
	if got := s.inflight.load(endpointID(a), t0.Add(time.Second)); got.Tokens != 0 || got.Count != 1 || got.Decoding != 1 {
		t.Fatalf("non-streaming request: prefill must stop counting after its service time, the request stays: %+v", got)
	}
	if got := s.inflight.load(endpointID(a), t0.Add(3*time.Minute)); got.Count != 0 {
		t.Fatalf("a request must not count past the TTL: %+v", got)
	}
	s.ResponseBody(t.Context(), req2, &fwkrh.Response{StartOfStream: true, EndOfStream: true}, nil)
	if len(s.inflight.byReq) != 0 {
		t.Fatal("the response of a non-streaming request must remove it")
	}
	// an entry that never gets a response expires
	s.inflight.lastExp = time.Time{}
	addInflight(s.inflight, "r3", "ep", "srv", 100, 0.01, 0, time.Unix(0, 0), time.Unix(0, 0).Add(2*time.Minute))
	s.inflight.expire(time.Unix(0, 0).Add(3 * time.Minute))
	if len(s.inflight.byReq) != 0 {
		t.Fatal("stale entry must expire")
	}
	// a scored request that is never dispatched is swept after the TTL
	base := time.Unix(100, 0)
	s.lastSweep = time.Time{}
	s.now = func() time.Time { return base }
	s.Score(t.Context(), &fwksched.InferenceRequest{RequestID: "lost"}, []fwksched.Endpoint{a})
	s.now = func() time.Time { return base.Add(3 * time.Minute) }
	s.ResponseBody(t.Context(), &fwksched.InferenceRequest{RequestID: "other"}, &fwkrh.Response{EndOfStream: true}, nil)
	if len(s.pending) != 0 {
		t.Fatalf("pending estimates older than the TTL must be swept: %d left", len(s.pending))
	}
}

func TestConfigRequiresHardwareValues(t *testing.T) {
	full := withHardware(Config{})
	cases := map[string]func(*Config){
		"kv_bytes_per_token":     func(c *Config) { c.KVBytesPerToken = 0 },
		"prefill_tokens_per_sec": func(c *Config) { c.PrefillTokensPerSec = 0 },
		"l1_bandwidth":           func(c *Config) { c.BandwidthBytesPerSec = map[string]float64{attrlmcache.TierL2: 1e9} },
		"l2_bandwidth":           func(c *Config) { c.BandwidthBytesPerSec = map[string]float64{attrlmcache.TierL1: 1e9} },
	}
	for name, unset := range cases {
		t.Run(name, func(t *testing.T) {
			c := full
			unset(&c)
			if _, err := New(t.Context(), "x", c, nil); err == nil {
				t.Fatal("a missing hardware value must fail")
			}
		})
	}
}

func TestPrefixEndsAtATierWithoutBandwidth(t *testing.T) {
	s := newScorer(t, ModeTTFT)
	delete(s.cfg.BandwidthBytesPerSec, attrlmcache.TierP2P)
	res := &attrlmcache.ResidencyMatchInfo{Tiers: tiers(attrlmcache.TierP2P), Backends: make([]string, N/chunk), ChunkSize: chunk, PromptTokens: N}
	e := s.estimateFor(res, 0, N, 0, 0, 0, 0)
	if e.fetch != 0 || e.uncached != N {
		t.Fatalf("chunks on a tier without bandwidth must count as uncached: fetch %v uncached %d", e.fetch, e.uncached)
	}
}

func TestConfigValidation(t *testing.T) {
	if _, err := New(t.Context(), "x", withHardware(Config{Mode: "fast"}), nil); err == nil {
		t.Fatal("bad mode must fail")
	}
	if _, err := New(t.Context(), "x", withHardware(Config{BandwidthBytesPerSec: map[string]float64{"l1": -1}}), nil); err == nil {
		t.Fatal("bad bandwidth must fail")
	}
	if _, err := New(t.Context(), "x", withHardware(Config{PrefillTokensPerSec: -1}), nil); err == nil {
		t.Fatal("negative prefill rate must fail")
	}
	negative := -0.1
	if _, err := New(t.Context(), "x", withHardware(Config{NodeFetchWeight: &negative}), nil); err == nil {
		t.Fatal("negative node fetch weight must fail")
	}
	zero := 0.0
	s, err := New(t.Context(), "x", withHardware(Config{TieBand: &zero, IncompleteL1Weight: &zero, NodeFetchWeight: &zero, MeanUncachedTokens: 1900}), nil)
	if err != nil || s.tieBand != 0 || s.l1Weight != 0 || s.nodeFetchW != 0 || s.cfg.MeanComputeSeconds != 0.1 {
		t.Fatalf("explicit zeros and the token form of the mean service must be accepted: %v %+v", err, s)
	}
}

func TestNodeFetchWeightScalesTheNodeFetchLoad(t *testing.T) {
	l1 := &attrlmcache.ResidencyMatchInfo{Tiers: tiers(attrlmcache.TierL1), Backends: make([]string, N/chunk), ChunkSize: chunk, PromptTokens: N}
	fetch := float64(N) * 147456 / 17e9
	scorer := func(w *float64) *Scorer {
		s, err := New(t.Context(), "ttft", withHardware(Config{ResidencyProducerName: "res", PrefixMatchInfoProducerName: "pp", NodeFetchWeight: w}), nil)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	one, half, zero := 1.0, 0.5, 0.0
	for _, c := range []struct {
		name string
		w    *float64
		want float64 // of 1 s of fetch in flight on the node
	}{{"unset", nil, 0.2}, {"1, every second in flight", &one, 1}, {"0.5", &half, 0.5}, {"0, the term is off", &zero, 0}} {
		s := scorer(c.w)
		// 0.04 s of prefill and 1 request of this EPP on the pod, 1 s of fetch in flight on its node
		e := s.estimateFor(l1, 0, N, 0, 0.04, 1, 1.0)
		own := 0.04 + s.cfg.PerRequestSeconds
		if !near(e.waitNodeFetch, c.want) || !near(e.wait, own+c.want) || !near(e.ttft, s.cfg.FixedSeconds+own+c.want+fetch) {
			t.Errorf("%s: a request that fetches is charged %.3f of 1 s, want %.3f (wait %.3f, ttft %.3f)", c.name, e.waitNodeFetch, c.want, e.wait, e.ttft)
		}
		// a request that needs no fetch pays nothing, at any weight
		if e := s.estimateFor(nil, N, N, 0, 0.04, 1, 1.0); e.waitNodeFetch != 0 || !near(e.wait, own) {
			t.Errorf("%s: a GPU hit must not pay for the node's fetches: %+v", c.name, e)
		}
	}

	// The choice: an L1 copy on a node with 0.5 s of fetch in flight against
	// an L2 copy on an idle node. The L1 fetch costs 71 ms, the L2 fetch
	// 268 ms. At the weight 1 the charge of 0.5 s sends the request to the
	// L2 copy. At the default the charge is 0.1 s and the L1 copy keeps it.
	for _, c := range []struct {
		w      *float64
		wantL1 bool
	}{{&one, false}, {nil, true}, {&zero, true}} {
		s := scorer(c.w)
		now := s.now()
		addInflight(s.inflight, "busy", "other-pod-on-A", "srv-l1A", 0, 0, 0.5, now, now.Add(time.Minute))
		l1A := pod(s, podSpec{name: "l1A", tiers: tiers(attrlmcache.TierL1)})
		l2B := pod(s, podSpec{name: "l2B", tiers: tiers(attrlmcache.TierL2)})
		scores := s.Score(t.Context(), &fwksched.InferenceRequest{RequestID: "r1"}, []fwksched.Endpoint{l1A, l2B})
		if gotL1 := scores[l1A] == 1 && scores[l2B] < 1; gotL1 != c.wantL1 {
			t.Errorf("weight %v: the L1 copy on the fetching node keeps the request: %v, want %v (%v)", s.nodeFetchW, gotL1, c.wantL1, scores)
		}
		if !c.wantL1 && !(scores[l2B] == 1 && scores[l1A] < 1) {
			t.Errorf("weight %v: the L2 copy on the idle node must win: %v", s.nodeFetchW, scores)
		}
	}
}

func TestFetchLoadCountsOnTheNodeOnlyForRequestsThatFetch(t *testing.T) {
	s := newScorer(t, ModeTTFT)
	now := s.now()
	// node A's LMCache server has 0.5 s of fetches in flight (from any of its pods)
	addInflight(s.inflight, "busy", "other-pod-on-A", "srv-gpuA", 0, 0, 0.5, now, now.Add(time.Minute))
	// a pod on node A with the GPU copy against a pod on node B with the L1 copy:
	// the request needs no fetch on A, so A's fetch load must not move it
	gpuA := pod(s, podSpec{name: "gpuA", gpu: N})
	l1B := pod(s, podSpec{name: "l1B", tiers: tiers(attrlmcache.TierL1)})
	scores := s.Score(t.Context(), &fwksched.InferenceRequest{RequestID: "r1"}, []fwksched.Endpoint{gpuA, l1B})
	if scores[gpuA] != 1 || scores[l1B] >= 1 {
		t.Fatalf("the GPU copy must keep the request although its node is fetching: %v", scores)
	}
	// two pods that both need an L2 fetch: the one on the idle node wins
	l2A := pod(s, podSpec{name: "gpuA", tiers: tiers(attrlmcache.TierL2)})
	l2B := pod(s, podSpec{name: "l2B", tiers: tiers(attrlmcache.TierL2)})
	scores = s.Score(t.Context(), &fwksched.InferenceRequest{RequestID: "r2"}, []fwksched.Endpoint{l2A, l2B})
	if scores[l2B] != 1 || scores[l2A] >= 1 {
		t.Fatalf("a request that fetches must avoid the node with fetches in flight: %v", scores)
	}
}

func TestObservedServerRetrievesRaiseTheNodeFetchLoad(t *testing.T) {
	s := newScorer(t, ModeTTFT)
	s.meanFch = 0.3 // as learned from earlier fetching requests
	// two L1 copies on two nodes; node A's LMCache server reports 3 retrieves in flight
	l1A := pod(s, podSpec{name: "l1A", tiers: tiers(attrlmcache.TierL1), retrieves: 3})
	l1B := pod(s, podSpec{name: "l1B", tiers: tiers(attrlmcache.TierL1)})
	scores := s.Score(t.Context(), &fwksched.InferenceRequest{RequestID: "r1"}, []fwksched.Endpoint{l1A, l1B})
	if scores[l1B] != 1 || scores[l1A] >= 1 {
		t.Fatalf("the observed load of A's server must send a fetching request to B: %v", scores)
	}
	// the request that needs no fetch is not delayed by the server's retrieves
	gpuA := pod(s, podSpec{name: "gpuA", gpu: N, retrieves: 3})
	scores = s.Score(t.Context(), &fwksched.InferenceRequest{RequestID: "r2"}, []fwksched.Endpoint{gpuA, l1B})
	if scores[gpuA] != 1 || scores[l1B] >= 1 {
		t.Fatalf("a GPU hit must not pay for the server's retrieves: %v", scores)
	}
	// the floor is the larger of the two sides: when this EPP's own table
	// already holds more fetch on the node, the observed count adds nothing
	now := s.now()
	addInflight(s.inflight, "mine", "other-pod-on-A", "srv-l1A", 0, 0, 2.0, now, now.Add(time.Minute))
	var res *attrlmcache.ResidencyMatchInfo
	if v, ok := l1A.Get(s.residencyDK); ok {
		res = v.(*attrlmcache.ResidencyMatchInfo)
	}
	e := s.estimateFor(res, 0, N, 0, 0, 0, 2.0)
	if want := defaultNodeFetchWeight * 2.0; !near(e.wait, want) {
		t.Fatalf("wait %.3f, want the table's 2.0 s at the default weight: %.3f", e.wait, want)
	}
	// without a learned or configured mean fetch time the observed count cannot be priced
	s.meanFch = 0
	s.inflight.remove("mine")
	scores = s.Score(t.Context(), &fwksched.InferenceRequest{RequestID: "r3"}, []fwksched.Endpoint{l1A, l1B})
	if scores[l1A] != 1 || scores[l1B] != 1 {
		t.Fatalf("with no mean fetch time the two L1 copies tie: %v", scores)
	}
}

func TestAccuracyIsMeasuredOnTheFirstToken(t *testing.T) {
	s := newScorer(t, ModeTTFT)
	t0 := time.Unix(1000, 0)
	s.now = func() time.Time { return t0 }
	a := pod(s, podSpec{name: "a", tiers: tiers(attrlmcache.TierL1)})
	req := &fwksched.InferenceRequest{RequestID: "r1", Body: &fwkrequest.InferenceRequestBody{Stream: true}}
	s.Score(t.Context(), req, []fwksched.Endpoint{a})
	res := &fwksched.SchedulingResult{PrimaryProfileName: "default", ProfileResults: map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{a}}}}
	if err := s.PreRequest(t.Context(), req, res); err != nil {
		t.Fatal(err)
	}
	est := s.cfg.FixedSeconds + 8192*147456/17e9
	if m := s.meanFetch(); m < est-s.cfg.FixedSeconds-1e-6 || m > est-s.cfg.FixedSeconds+1e-6 {
		t.Fatalf("mean fetch must learn from a fetching request: %v", m)
	}
	// headers at admission: nothing measured yet
	s.ResponseHeader(t.Context(), req, nil, nil)
	if s.acc.N != 0 {
		t.Fatal("headers do not mean first token")
	}
	s.now = func() time.Time { return t0.Add(150 * time.Millisecond) }
	s.ResponseBody(t.Context(), req, &fwkrh.Response{StartOfStream: true}, nil)
	if s.acc.N != 1 || s.acc.Under != 1 || s.acc.MeanActual < 0.149 || s.acc.MeanActual > 0.151 || s.acc.MeanEst < est-1e-6 || s.acc.MeanEst > est+1e-6 || s.acc.MeanError < 0.15-est-1e-6 {
		t.Fatalf("one measurement: %+v (estimate %.4f)", s.acc, est)
	}
	// later chunks of the same stream are not measured again
	s.ResponseBody(t.Context(), req, &fwkrh.Response{}, nil)
	s.ResponseBody(t.Context(), req, &fwkrh.Response{EndOfStream: true}, nil)
	if s.acc.N != 1 {
		t.Fatalf("measured %d times, want 1", s.acc.N)
	}
	// a non-streaming response's first chunk is the whole response: not a TTFT
	req2 := &fwksched.InferenceRequest{RequestID: "r2", Body: &fwkrequest.InferenceRequestBody{Stream: false}}
	s.Score(t.Context(), req2, []fwksched.Endpoint{a})
	_ = s.PreRequest(t.Context(), req2, res)
	s.ResponseBody(t.Context(), req2, &fwkrh.Response{StartOfStream: true, EndOfStream: true}, nil)
	if s.acc.N != 1 {
		t.Fatal("a non-streaming response must not count as a TTFT measurement")
	}
}

func TestInflightRequestsChargeAServiceCostEach(t *testing.T) {
	s := newScorer(t, ModeTTFT)
	s.setPerRequest(0.05)
	res := &attrlmcache.ResidencyMatchInfo{Server: "srv", Tiers: tiers(attrlmcache.TierL1), Backends: make([]string, N/chunk), ChunkSize: chunk, TotalChunks: N / chunk, PromptTokens: N}
	// two requests ahead on the pod with 14 ms of prefill between them: each also costs its service slot
	e := s.estimateFor(res, N, N, 0, 0.014, 2, 0)
	if e.wait < 0.114-1e-9 || e.wait > 0.114+1e-9 {
		t.Fatalf("wait %.4f, want 0.014 + 2 x 0.05", e.wait)
	}
	// nothing ahead: no service cost
	if e := s.estimateFor(res, N, N, 0, 0, 0, 0); e.wait != 0 {
		t.Fatalf("wait %.4f, want 0 with nothing in flight", e.wait)
	}
	// the engine's waiting queue (requests other EPP replicas sent) counts the same cost per request
	s.meanCmp = 0.01
	e = s.estimateFor(res, N, N, 3, 0, 0, 0)
	if e.wait < 0.18-1e-9 || e.wait > 0.18+1e-9 {
		t.Fatalf("wait %.4f, want 3 x (0.01 + 0.05)", e.wait)
	}
	// fetch-only mode has no queue term
	f := newScorer(t, ModeFetchOnly)
	f.setPerRequest(0.05)
	if e := f.estimateFor(res, N, N, 3, 0.014, 2, 0); e.wait != 0 {
		t.Fatalf("fetch-only mode must not charge the queue: %.4f", e.wait)
	}
}

func TestPerRequestCostLearnsFromTheResidualPerRequestAhead(t *testing.T) {
	s := newScorer(t, ModeTTFT) // default seed 0.04, learning on
	if k := s.perRequest(); k < 0.04-1e-9 || k > 0.04+1e-9 {
		t.Fatalf("seed %.4f, want the 0.04 default", k)
	}
	t0 := time.Unix(1000, 0)
	s.now = func() time.Time { return t0 }
	a := pod(s, podSpec{name: "a", gpu: N})
	res := &fwksched.SchedulingResult{PrimaryProfileName: "default", ProfileResults: map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{a}}}}
	r1 := &fwksched.InferenceRequest{RequestID: "r1", Body: &fwkrequest.InferenceRequestBody{Stream: true}}
	s.Score(t.Context(), r1, []fwksched.Endpoint{a})
	_ = s.PreRequest(t.Context(), r1, res)
	r2 := &fwksched.InferenceRequest{RequestID: "r2", Body: &fwkrequest.InferenceRequestBody{Stream: true}}
	s.Score(t.Context(), r2, []fwksched.Endpoint{a})
	_ = s.PreRequest(t.Context(), r2, res)
	e1, e2 := s.inflight.byReq["r1"], s.inflight.byReq["r2"]
	if e1.ahead != 0 || e2.ahead != 1 {
		t.Fatalf("requests ahead at dispatch: r1 %d (want 0), r2 %d (want 1)", e1.ahead, e2.ahead)
	}
	if e2.ttft < e1.ttft+0.04-1e-9 {
		t.Fatalf("r2's estimate %.4f must carry r1's service cost over r1's %.4f", e2.ttft, e1.ttft)
	}
	if got := s.inflight.load(endpointID(a), t0); got.Count != 2 {
		t.Fatalf("in-flight count %d, want 2", got.Count)
	}
	// r1 had nothing ahead: its residual says nothing about the per-request cost
	s.now = func() time.Time { return t0.Add(time.Duration((e1.ttft + 0.1) * float64(time.Second))) }
	s.ResponseBody(t.Context(), r1, &fwkrh.Response{StartOfStream: true}, nil)
	if k := s.perRequest(); k < 0.04-1e-9 || k > 0.04+1e-9 {
		t.Fatalf("a request with nothing ahead must not move the cost: %.4f", k)
	}
	// r2 came 100 ms later than its estimate with one request ahead: the cost moves up by 0.02 x 0.1
	s.now = func() time.Time { return t0.Add(time.Duration((e2.ttft + 0.1) * float64(time.Second))) }
	s.ResponseBody(t.Context(), r2, &fwkrh.Response{StartOfStream: true}, nil)
	if k := s.perRequest(); k < 0.042-1e-9 || k > 0.042+1e-9 {
		t.Fatalf("learned cost %.4f, want 0.042", k)
	}
	// a large overestimate pulls it down, but not below the floor
	s.learnPerRequest(-10, 1)
	if k := s.perRequest(); k != 0.01 {
		t.Fatalf("cost must stop at the 0.01 floor: %.4f", k)
	}
	// a large underestimate pushes it up, but not above the cap
	for i := 0; i < 20; i++ {
		s.learnPerRequest(100, 1)
	}
	if k := s.perRequest(); k != maxLearnedSeconds {
		t.Fatalf("cost must stop at the cap: %.4f", k)
	}
	// the floor is configurable, 0 included
	zero := 0.0
	z, err := New(t.Context(), "ttft", withHardware(Config{Mode: ModeTTFT, MinPerRequestSeconds: &zero}), nil)
	if err != nil {
		t.Fatal(err)
	}
	z.learnPerRequest(-10, 1)
	if k := z.perRequest(); k != 0 {
		t.Fatalf("an explicit floor of 0 must be accepted: %.4f", k)
	}
	neg := -0.1
	if _, err := New(t.Context(), "x", withHardware(Config{MinPerRequestSeconds: &neg}), nil); err == nil {
		t.Fatal("negative floor must fail")
	}
	// configured as fixed: no learning
	off := false
	f, err := New(t.Context(), "ttft", withHardware(Config{Mode: ModeTTFT, PerRequestSeconds: 0.07, LearnPerRequestSeconds: &off}), nil)
	if err != nil {
		t.Fatal(err)
	}
	f.learnPerRequest(1, 1)
	if k := f.perRequest(); k != 0.07 {
		t.Fatalf("fixed cost must stay: %.4f", k)
	}
	// negative is invalid
	if _, err := New(t.Context(), "x", withHardware(Config{PerRequestSeconds: -1}), nil); err == nil {
		t.Fatal("negative per-request cost must fail")
	}
}

// dispatch scores one streaming request on ep, sends it there and returns
// its in-flight entry.
func dispatch(t *testing.T, s *Scorer, id string, ep fwksched.Endpoint) (*fwksched.InferenceRequest, inflightEntry) {
	t.Helper()
	req := &fwksched.InferenceRequest{RequestID: id, Body: &fwkrequest.InferenceRequestBody{Stream: true}}
	s.Score(t.Context(), req, []fwksched.Endpoint{ep})
	res := &fwksched.SchedulingResult{PrimaryProfileName: "default", ProfileResults: map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{ep}}}}
	if err := s.PreRequest(t.Context(), req, res); err != nil {
		t.Fatal(err)
	}
	e, ok := s.inflight.byReq[id]
	if !ok {
		t.Fatalf("%s is not in the in-flight table", id)
	}
	return req, e
}

func near(got, want float64) bool { return got > want-1e-9 && got < want+1e-9 }

func TestDecodingRequestsCountAsRequestsAhead(t *testing.T) {
	s := newScorer(t, ModeTTFT)
	t0 := time.Unix(1000, 0)
	s.now = func() time.Time { return t0 }
	busy := pod(s, podSpec{name: "busy", gpu: N})
	idle := pod(s, podSpec{name: "idle", gpu: N})
	r1, e1 := dispatch(t, s, "r1", busy)
	// r1 gets its first token and decodes from here
	s.now = func() time.Time { return t0.Add(50 * time.Millisecond) }
	s.ResponseBody(t.Context(), r1, &fwkrh.Response{StartOfStream: true}, nil)
	k, c := s.perRequest(), s.fixedSeconds()
	// the next request sees r1 ahead on the busy pod: its estimate carries k
	scores := s.Score(t.Context(), &fwksched.InferenceRequest{RequestID: "probe"}, []fwksched.Endpoint{busy, idle})
	if want := c / (c + k); scores[idle] != 1 || !near(scores[busy], want) {
		t.Fatalf("a pod with one request in decode must score C/(C+k) = %.4f against an idle pod: %v", want, scores)
	}
	_, e2 := dispatch(t, s, "r2", busy)
	if e2.ahead != 1 || !near(e2.wait, k) || !near(e2.ttft, e1.ttft-e1.wait+(c-0.03)+k) {
		t.Fatalf("r2 behind a request in decode: ahead %d (want 1), wait %.4f (want k = %.4f), ttft %.4f", e2.ahead, e2.wait, k, e2.ttft)
	}
	// r1 ends: the pod is not charged for it
	s.ResponseBody(t.Context(), r1, &fwkrh.Response{EndOfStream: true}, nil)
	if got := s.inflight.load(endpointID(busy), s.now()); got.Count != 1 {
		t.Fatalf("after r1's last token only r2 counts: %+v", got)
	}
}

func TestFixedCostLearnsFromRequestsWithNothingAhead(t *testing.T) {
	s := newScorer(t, ModeTTFT) // default seed 0.03, learning on
	t0 := time.Unix(1000, 0)
	s.now = func() time.Time { return t0 }
	// 1,024 uncached tokens: 53.9 ms of prefill, no fetch
	a := pod(s, podSpec{name: "a", gpu: N - 1024})
	r1, e1 := dispatch(t, s, "r1", a)
	if e1.ahead != 0 || e1.wait != 0 || e1.fetch != 0 || !near(e1.compute, 1024/19000.0) {
		t.Fatalf("r1 must have nothing ahead, no wait and no fetch: %+v", e1)
	}
	// first token 80 ms past the prefill: one sample of C at 0.08
	s.now = func() time.Time { return t0.Add(time.Duration((e1.compute + 0.08) * float64(time.Second))) }
	s.ResponseBody(t.Context(), r1, &fwkrh.Response{StartOfStream: true}, nil)
	if c := s.fixedSeconds(); !near(c, 0.03+0.02*(0.08-0.03)) {
		t.Fatalf("learned C %.5f, want 0.031", c)
	}
	if k := s.perRequest(); !near(k, 0.04) {
		t.Fatalf("a request with nothing ahead must not move k: %.4f", k)
	}
	// later chunks of the same stream are not a second sample
	s.ResponseBody(t.Context(), r1, &fwkrh.Response{}, nil)
	s.ResponseBody(t.Context(), r1, &fwkrh.Response{EndOfStream: true}, nil)
	if c := s.fixedSeconds(); !near(c, 0.031) {
		t.Fatalf("one stream is one sample: %.5f", c)
	}
	// the new C is in the next estimate and in the state dump
	_, e2 := dispatch(t, s, "r2", a)
	if !near(e2.ttft, 0.031+e2.compute) {
		t.Fatalf("estimate %.5f must use the learned C", e2.ttft)
	}
	// with a request ahead the sample belongs to k
	r3, e3 := dispatch(t, s, "r3", a)
	if e3.ahead != 1 {
		t.Fatalf("r3 ahead %d, want 1", e3.ahead)
	}
	s.ResponseBody(t.Context(), r3, &fwkrh.Response{StartOfStream: true}, nil)
	if c := s.fixedSeconds(); !near(c, 0.031) {
		t.Fatalf("a request with requests ahead must not move C: %.5f", c)
	}
	// a request that waited on the engine queue is not a sample of C
	s.inflight = newInflightTable(s.ttl)
	k0 := s.perRequest()
	w := pod(s, podSpec{name: "w", gpu: N, waiting: 2})
	r4, e4 := dispatch(t, s, "r4", w)
	if e4.ahead != 0 || e4.wait == 0 {
		t.Fatalf("r4 must have a queue wait from the engine and nothing ahead in the table: %+v", e4)
	}
	s.now = func() time.Time { return s.inflight.byReq["r4"].at.Add(time.Second) }
	s.ResponseBody(t.Context(), r4, &fwkrh.Response{StartOfStream: true}, nil)
	if c, k := s.fixedSeconds(), s.perRequest(); !near(c, 0.031) || !near(k, k0) {
		t.Fatalf("a request with a queue wait and nothing ahead must move neither C (%.5f) nor k (%.4f)", c, k)
	}
	// bounds: 1 ms and 2 s
	for i := 0; i < 400; i++ {
		s.learnFixed(-10)
	}
	if c := s.fixedSeconds(); c != minFixedSeconds {
		t.Fatalf("C must stop at the floor: %v", c)
	}
	for i := 0; i < 400; i++ {
		s.learnFixed(100)
	}
	if c := s.fixedSeconds(); c != maxLearnedSeconds {
		t.Fatalf("C must stop at the cap: %v", c)
	}
	// configured as fixed: no learning
	off := false
	f, err := New(t.Context(), "ttft", withHardware(Config{Mode: ModeTTFT, FixedSeconds: 0.05, LearnFixedSeconds: &off}), nil)
	if err != nil {
		t.Fatal(err)
	}
	f.learnFixed(1)
	if c := f.fixedSeconds(); c != 0.05 {
		t.Fatalf("fixed C must stay: %v", c)
	}
}

func TestRequestsThatFetchTeachNeitherCostNorFixed(t *testing.T) {
	s := newScorer(t, ModeTTFT)
	t0 := time.Unix(1000, 0)
	s.now = func() time.Time { return t0 }
	a := pod(s, podSpec{name: "a", tiers: tiers(attrlmcache.TierL2)}) // 268 ms of L2 fetch
	late := func() { s.now = func() time.Time { return t0.Add(2 * time.Second) } }
	// nothing ahead: would be a sample of C
	r1, e1 := dispatch(t, s, "r1", a)
	if e1.fetch == 0 || e1.ahead != 0 {
		t.Fatalf("r1 must fetch with nothing ahead: %+v", e1)
	}
	// one request ahead: would be a sample of k
	r2, e2 := dispatch(t, s, "r2", a)
	if e2.fetch == 0 || e2.ahead != 1 {
		t.Fatalf("r2 must fetch with one request ahead: %+v", e2)
	}
	late()
	s.ResponseBody(t.Context(), r1, &fwkrh.Response{StartOfStream: true}, nil)
	s.ResponseBody(t.Context(), r2, &fwkrh.Response{StartOfStream: true}, nil)
	if c, k := s.fixedSeconds(), s.perRequest(); !near(c, 0.03) || !near(k, 0.04) {
		t.Fatalf("a slow fetch must move neither C (%.5f) nor k (%.4f)", c, k)
	}
	if s.acc.N != 2 {
		t.Fatalf("the accuracy metrics still measure requests that fetch: %d", s.acc.N)
	}
}

func TestAbortBeforeAnyBodyIsNotAMeasurement(t *testing.T) {
	s := newScorer(t, ModeTTFT)
	a := pod(s, podSpec{name: "a", gpu: N})
	r1, _ := dispatch(t, s, "r1", a)
	s.ResponseBody(t.Context(), r1, nil, nil)
	if len(s.inflight.byReq) != 0 {
		t.Fatal("an aborted request must leave the table")
	}
	if c := s.fixedSeconds(); s.acc.N != 0 || !near(c, 0.03) {
		t.Fatalf("an abort is not a first token: n %d, C %.5f", s.acc.N, c)
	}
}
