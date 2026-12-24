//go:build decodeonlybench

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

// Hermetic CPU benchmark of flowControl.decodeOnlyAdmission.
//
// It runs the in-process router (runRouter, the [render, conditional-decode, prefill, decode] pipeline with
// kv-nixl, and an EPP with flow control) against simulated prefill and decode pods, and compares three arms: the
// mode off, the short class only, and the short and cache-hit classes. Most scenarios gate flow control on
// stage-scoped concurrency detectors; the scenarios suffixed /utilization gate it on utilization-detector, which
// reads the queue depth the pods report on /metrics. Run it with
//
//	go test -tags decodeonlybench -run TestDecodeOnlyAdmissionBench -timeout 120m -v ./cmd/router/
//
// or make bench-decode-only-admission. DOA_REPS (default 5) sets the runs per arm and scenario, DOA_REQUESTS
// (default 400) the requests per run, DOA_SCENARIOS a comma-separated subset of scenario names, DOA_ARMS a subset
// of arm names, and DOA_OUT a file to write the result tables to. Runs are interleaved across arms, and run i of
// every arm replays the same workload (seed i), so each arm is also reported as paired differences from the off
// arm. A cell reads the median over the runs and, for latencies and throughput, the range [min-max].
//
// A request's class is what the workload intended: short (at most shortPromptTokens), shared (extends an earlier
// prompt, up to cacheHit.maxPromptTokens), shared>cap (longer), or full (a fresh prompt above shortPromptTokens). A
// shared request hits the prefix cache only if the prompt it extends is still cached where it lands.
//
// The pods are step-loop simulations of a continuous-batching engine. Each step lasts a fixed base time plus a
// time per prompt token computed in the step; a running sequence emits one output token per step once its prompt
// is computed, and at most a fixed number of prompt tokens are computed per step (chunked prefill), so a local
// prefill on a decode pod slows the streams running there. Each pod keeps a prefix cache of 16-token blocks: it
// looks a prompt up when the sequence enters the running batch, computes only the uncached part, and caches the
// prompt's blocks once they are computed (or, on a decode pod, once prefill's KV arrives). A decode pod that
// receives KV from prefill (kv_transfer_params.remote_block_ids) computes no prompt tokens. The workload sends
// token-array completions so the render step needs no rendering service. Nothing here models KV transfer time,
// network latency or GPU memory.
package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"io"
	"math"
	"math/rand/v2"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/require"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"
)

const (
	benchBlockSize       = 16
	benchNonCachedTokens = 256
	benchShortTokens     = 192
	benchCacheHitMax     = 4096
	benchModel           = "m"
)

// simEngine is a step-loop simulation of a continuous-batching engine.
type simEngine struct {
	stepBase time.Duration
	perToken time.Duration
	chunk    int
	maxSeqs  int

	mu      sync.Mutex
	wake    chan struct{}
	waiting []*simSeq
	running []*simSeq
	// cache maps a cached block to its last use; cacheBlocks > 0 bounds it, evicting the least recently used.
	cache       map[uint64]uint64
	cacheBlocks int
	clock       uint64

	inflight     int
	localPrefill int64
	// pool, when set, counts the sequences in flight over every engine that shares it.
	pool *poolGauge
}

// poolGauge tracks the sequences in flight over a set of engines and the highest simultaneous value.
type poolGauge struct {
	mu        sync.Mutex
	cur, peak int
}

func (g *poolGauge) add(d int) {
	if g == nil {
		return
	}
	g.mu.Lock()
	g.cur += d
	g.peak = max(g.peak, g.cur)
	g.mu.Unlock()
}

func (g *poolGauge) peakValue() int {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.peak
}

type simSeq struct {
	hashes   []uint64
	remoteKV bool
	prefill  int
	out      int
	tokens   chan struct{}
}

func newSimEngine(stepBase, perToken time.Duration, chunk, maxSeqs, cacheBlocks int) *simEngine {
	return &simEngine{stepBase: stepBase, perToken: perToken, chunk: chunk, maxSeqs: maxSeqs,
		wake: make(chan struct{}, 1), cache: map[uint64]uint64{}, cacheBlocks: cacheBlocks}
}

// insertLocked records blocks as cached. e.mu must be held.
func (e *simEngine) insertLocked(hashes []uint64) {
	for _, h := range hashes {
		e.clock++
		e.cache[h] = e.clock
	}
	e.evict()
}

// startLocked moves a waiting sequence into the running batch: the engine looks its prompt up in the prefix cache
// at that point, as a real scheduler does. KV that prefill transferred is in the cache at once; a local prefill
// caches its blocks once computed. e.mu must be held.
func (e *simEngine) startLocked(seq *simSeq) {
	if seq.remoteKV {
		e.insertLocked(seq.hashes)
		return
	}
	cached := 0
	for _, h := range seq.hashes {
		if _, ok := e.cache[h]; !ok {
			break
		}
		e.clock++
		e.cache[h] = e.clock
		cached += benchBlockSize
	}
	seq.prefill = max(seq.prefill-cached, 1)
	e.localPrefill += int64(seq.prefill)
}

// metrics renders the engine state in the vLLM metric names the router's default metrics extractor reads. The
// KV cache usage is the share of a nominal per-engine capacity held by running sequences.
func (e *simEngine) metrics() string {
	e.mu.Lock()
	waiting, running := len(e.waiting), len(e.running)
	e.mu.Unlock()
	return fmt.Sprintf("# TYPE vllm:num_requests_waiting gauge\nvllm:num_requests_waiting{model_name=%q} %d\n"+
		"# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running{model_name=%q} %d\n"+
		"# TYPE vllm:kv_cache_usage_perc gauge\nvllm:kv_cache_usage_perc{model_name=%q} %g\n",
		benchModel, waiting, benchModel, running, benchModel, float64(running)/float64(max(e.maxSeqs, 1))*0.5)
}

// evict drops the least recently used blocks above the cache bound. It is linear in the cache size, which the
// benchmark keeps small when it bounds the cache.
func (e *simEngine) evict() {
	for e.cacheBlocks > 0 && len(e.cache) > e.cacheBlocks {
		var oldest uint64
		oldestUse := uint64(math.MaxUint64)
		for h, use := range e.cache {
			if use < oldestUse {
				oldest, oldestUse = h, use
			}
		}
		delete(e.cache, oldest)
	}
}

func blockHashes(tokens []uint32) []uint64 {
	h := fnv.New64a()
	var buf [4]byte
	hashes := make([]uint64, 0, len(tokens)/benchBlockSize)
	for i, tok := range tokens {
		binary.LittleEndian.PutUint32(buf[:], tok)
		_, _ = h.Write(buf[:])
		if (i+1)%benchBlockSize == 0 {
			hashes = append(hashes, h.Sum64())
		}
	}
	return hashes
}

// submit queues a sequence. remoteKV marks a decode leg whose prompt KV came from prefill.
func (e *simEngine) submit(tokens []uint32, out int, remoteKV bool) *simSeq {
	seq := &simSeq{hashes: blockHashes(tokens), remoteKV: remoteKV, out: max(out, 1)}
	seq.tokens = make(chan struct{}, seq.out)
	if !remoteKV {
		seq.prefill = len(tokens)
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	e.waiting = append(e.waiting, seq)
	e.inflight++
	e.pool.add(1)
	select {
	case e.wake <- struct{}{}:
	default:
	}
	return seq
}

func (e *simEngine) run(ctx context.Context) {
	type planned struct {
		seq *simSeq
		pf  int
	}
	for {
		e.mu.Lock()
		for len(e.running) < e.maxSeqs && len(e.waiting) > 0 {
			e.startLocked(e.waiting[0])
			e.running = append(e.running, e.waiting[0])
			e.waiting = e.waiting[1:]
		}
		if len(e.running) == 0 {
			e.mu.Unlock()
			select {
			case <-e.wake:
				continue
			case <-ctx.Done():
				return
			}
		}
		budget, prefillTokens := e.chunk, 0
		plan := make([]planned, 0, len(e.running))
		for _, s := range e.running {
			pf := 0
			if s.prefill > 0 {
				pf = min(s.prefill, budget)
				budget -= pf
				prefillTokens += pf
				if pf == 0 {
					continue
				}
			}
			plan = append(plan, planned{seq: s, pf: pf})
		}
		e.mu.Unlock()

		select {
		case <-time.After(e.stepBase + time.Duration(prefillTokens)*e.perToken):
		case <-ctx.Done():
			return
		}

		e.mu.Lock()
		for _, p := range plan {
			s := p.seq
			if p.pf > 0 {
				s.prefill -= p.pf
				if s.prefill > 0 {
					continue
				}
				e.insertLocked(s.hashes)
			}
			s.tokens <- struct{}{}
			s.out--
			if s.out == 0 {
				close(s.tokens)
				e.running = slices.DeleteFunc(e.running, func(r *simSeq) bool { return r == s })
				e.inflight--
				e.pool.add(-1)
			}
		}
		e.mu.Unlock()
	}
}

type simBody struct {
	Prompt           []uint32       `json:"prompt"`
	MaxTokens        int            `json:"max_tokens"`
	Stream           bool           `json:"stream"`
	KVTransferParams map[string]any `json:"kv_transfer_params"`
}

const simChunk = `{"id":"cmpl-1","object":"text_completion","model":"m","choices":[{"index":0,"text":"x","finish_reason":null}]}`

// startSimPod serves POSTs from engine e. A prefill pod answers with the kv_transfer_params decode needs.
func startSimPod(ctx context.Context, t *testing.T, e *simEngine, prefill bool) string {
	t.Helper()
	go e.run(ctx)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet && r.URL.Path == "/metrics" {
			w.Header().Set("Content-Type", "text/plain; version=0.0.4")
			_, _ = io.WriteString(w, e.metrics())
			return
		}
		if r.Method != http.MethodPost {
			http.NotFound(w, r)
			return
		}
		var body simBody
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		remoteKV := false
		if ids, ok := body.KVTransferParams["remote_block_ids"].([]any); ok && len(ids) > 0 {
			remoteKV = true
		}
		out := body.MaxTokens
		if prefill {
			out = 1
		}
		seq := e.submit(body.Prompt, out, remoteKV)
		if prefill || !body.Stream {
			n := 0
			for range seq.tokens {
				n++
			}
			w.Header().Set("Content-Type", "application/json")
			resp := map[string]any{
				"id": "cmpl-1", "object": "text_completion", "model": benchModel,
				"choices": []any{map[string]any{"index": 0, "text": strings.Repeat("x", n), "finish_reason": "length"}},
			}
			if prefill {
				resp["kv_transfer_params"] = map[string]any{"remote_block_ids": []int{1}, "remote_engine_id": "prefill",
					"remote_host": "127.0.0.1", "remote_port": 1, "do_remote_prefill": true, "do_remote_decode": false}
			}
			_ = json.NewEncoder(w).Encode(resp)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)
		for range seq.tokens {
			_, _ = io.WriteString(w, "data: "+simChunk+"\n\n")
			if flusher != nil {
				flusher.Flush()
			}
		}
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	t.Cleanup(srv.Close)
	return srv.Listener.Addr().String()
}

type benchPod struct {
	name, role, addr string
}

func writeRoleEndpoints(t *testing.T, pods []benchPod) string {
	t.Helper()
	var b strings.Builder
	b.WriteString("endpoints:\n")
	for _, p := range pods {
		host, port, err := net.SplitHostPort(p.addr)
		require.NoError(t, err)
		fmt.Fprintf(&b, "  - name: %s\n    address: %q\n    port: %q\n    labels:\n      llm-d.ai/role: %s\n", p.name, host, port, p.role)
	}
	path := filepath.Join(t.TempDir(), "endpoints.yaml")
	require.NoError(t, os.WriteFile(path, []byte(b.String()), 0o600))
	return path
}

// benchArm is one configuration of decodeOnlyAdmission.
type benchArm struct {
	name   string
	config string // the decodeOnlyAdmission block, or "" for off
}

var benchArms = []benchArm{
	{name: "off"},
	{name: "short", config: fmt.Sprintf("decodeOnlyAdmission:\n  shortPromptTokens: %d\n", benchShortTokens)},
	{name: "short+cacheHit", config: fmt.Sprintf("decodeOnlyAdmission:\n  shortPromptTokens: %d\n  cacheHit:\n    maxPromptTokens: %d\n",
		benchShortTokens, benchCacheHitMax)},
}

// benchScenario is one load regime.
type benchScenario struct {
	name    string
	hitRate float64
	rate    float64 // requests per second, Poisson arrivals
	output  int     // output tokens per request
	// prefill pod
	prefillPerToken time.Duration
	prefillLimit    int // concurrency-detector maxConcurrency per prefill pod
	requests        int // requests per run; 0 uses DOA_REQUESTS
	decodeCacheBlk  int // decode pod prefix cache bound in 16-token blocks; 0 is unbounded
	// decode pods
	decodePods  int
	decodeSeqs  int // engine max sequences per decode pod
	decodeLimit int // concurrency-detector maxConcurrency per decode pod
	// utilization gates flow control on the default utilization-detector, fed by the pods' scraped queue depth,
	// instead of stage-scoped concurrency detectors. prefillLimit and decodeLimit then cap the engines' running
	// batch, and utilizationQueue is the detector's queueDepthThreshold.
	utilization      bool
	utilizationQueue int
}

// Prefill demand is the miss traffic: about rate * (1 - hitRate) * 0.4 * 2500 tokens per second. The
// prefill-saturated scenarios size the single prefill pod to about 80% of it.
var benchScenarios = []benchScenario{
	{name: "prefill-sat/hit0", hitRate: 0, rate: 40, output: 32, prefillPerToken: 30 * time.Microsecond,
		prefillLimit: 4, decodePods: 2, decodeSeqs: 32, decodeLimit: 32},
	{name: "prefill-sat/hit50", hitRate: 0.5, rate: 40, output: 32, prefillPerToken: 60 * time.Microsecond,
		prefillLimit: 4, decodePods: 2, decodeSeqs: 32, decodeLimit: 32},
	{name: "prefill-sat/hit90", hitRate: 0.9, rate: 40, output: 32, prefillPerToken: 300 * time.Microsecond,
		prefillLimit: 4, decodePods: 2, decodeSeqs: 32, decodeLimit: 32},
	{name: "decode-sat/hit50", hitRate: 0.5, rate: 50, output: 64, prefillPerToken: 5 * time.Microsecond,
		prefillLimit: 8, decodePods: 2, decodeSeqs: 6, decodeLimit: 6},
	{name: "low-load/hit50", hitRate: 0.5, rate: 5, output: 32, prefillPerToken: 30 * time.Microsecond,
		prefillLimit: 4, decodePods: 2, decodeSeqs: 32, decodeLimit: 32, requests: 120},
	// The decode pods hold about 24k tokens each, far less than the router's prefix index assumes, so the index
	// claims evicted prefixes: misclassified cache hits run a local prefill on decode, bounded by maxPromptTokens.
	{name: "prefill-sat/hit50/evicting-decode", hitRate: 0.5, rate: 40, output: 32, prefillPerToken: 60 * time.Microsecond,
		prefillLimit: 4, decodePods: 2, decodeSeqs: 32, decodeLimit: 32, decodeCacheBlk: 1536},
	// The same regimes gated on scraped queue depth: utilization-detector reports stage saturation without
	// counting dispatches against per-stage limits.
	{name: "prefill-sat/hit50/utilization", hitRate: 0.5, rate: 40, output: 32, prefillPerToken: 60 * time.Microsecond,
		prefillLimit: 4, decodePods: 2, decodeSeqs: 32, decodeLimit: 32, utilization: true, utilizationQueue: 4},
	{name: "decode-sat/hit50/utilization", hitRate: 0.5, rate: 50, output: 64, prefillPerToken: 5 * time.Microsecond,
		prefillLimit: 8, decodePods: 2, decodeSeqs: 6, decodeLimit: 6, utilization: true, utilizationQueue: 4},
}

// Request classes. A shared-prefix request extends an earlier prompt: it hits the decode pods' prefix cache only if
// the earlier prompt was computed, is still cached, and on the pod the request lands on, so the class says what the
// workload intended, not what the cache did.
const (
	classShort      = "short"
	classShared     = "shared"
	classSharedLong = "shared>cap"
	classFull       = "full"
)

type benchRequest struct {
	at     time.Duration
	prompt []uint32
	class  string
}

// genWorkload builds n requests. A fresh prompt is short (60%), medium (30%) or long (10%); a hit request, drawn
// with probability hitRate, extends an earlier medium or long prompt by 16 to 64 tokens.
func genWorkload(sc benchScenario, n int, seed uint64) []benchRequest {
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	var nextToken uint32 = 1
	fresh := func(k int) []uint32 {
		p := make([]uint32, k)
		for i := range p {
			p[i] = nextToken
			nextToken++
		}
		return p
	}
	var history [][]uint32
	reqs := make([]benchRequest, 0, n)
	var at time.Duration
	for range n {
		at += time.Duration(rng.ExpFloat64() / sc.rate * float64(time.Second))
		var prompt []uint32
		hit := false
		if rng.Float64() < sc.hitRate && len(history) > 0 {
			base := history[rng.IntN(len(history))]
			prompt = append(slices.Clone(base), fresh(16+rng.IntN(49))...)
			hit = true
		} else {
			switch u := rng.Float64(); {
			case u < 0.6:
				prompt = fresh(32 + rng.IntN(benchShortTokens-32+1))
			case u < 0.9:
				prompt = fresh(512 + rng.IntN(1537))
			default:
				prompt = fresh(4096 + rng.IntN(4097))
			}
		}
		class := classFull
		switch {
		case len(prompt) <= benchShortTokens:
			class = classShort
		case hit && len(prompt) <= benchCacheHitMax:
			class = classShared
		case hit:
			class = classSharedLong
		}
		if len(prompt) > benchShortTokens {
			history = append(history, prompt)
		}
		reqs = append(reqs, benchRequest{at: at, prompt: prompt, class: class})
	}
	return reqs
}

type benchResult struct {
	class  string
	status int
	ttft   time.Duration
	tpot   time.Duration // mean inter-token time after the first
}

type runStats struct {
	ttft        map[string][2]float64 // class -> p50, p99 in ms
	tpotP50     float64
	throughput  float64
	rejected    int
	failed      int
	peakDecode  int
	decodeLimit int
	localPF     int64
	doServed    float64
	doMiss      float64
	doRejected  float64
}

func percentile(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return math.NaN()
	}
	idx := int(math.Ceil(p*float64(len(sorted)))) - 1
	return sorted[max(0, min(idx, len(sorted)-1))]
}

// decodeOnlyCounts sums flow_control_decode_only_requests_total by outcome.
func decodeOnlyCounts(t *testing.T) map[string]float64 {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	out := map[string]float64{}
	for _, f := range families {
		if f.GetName() != "llm_d_epp_flow_control_decode_only_requests_total" {
			continue
		}
		for _, m := range f.GetMetric() {
			out[labelValue(m, "outcome")] += m.GetCounter().GetValue()
		}
	}
	return out
}

func labelValue(m *dto.Metric, name string) string {
	for _, l := range m.GetLabel() {
		if l.GetName() == name {
			return l.GetValue()
		}
	}
	return ""
}

func benchRouterConfig(endpoints string, sc benchScenario, arm benchArm) string {
	epp := fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates: [flowControl]
plugins:
  - name: file-disc
    type: file-discovery
    parameters:
      path: %q
      watchFile: false
  - type: token-producer
    parameters:
      backend: passthrough
  - type: approx-prefix-cache-producer
    parameters:
      blockSizeTokens: 64
      autoTune: false
  - type: prefix-cache-scorer
  - type: inflight-load-producer
  - type: active-request-scorer
  - type: prefill-filter
  - type: decode-filter
  - type: max-score-picker
  - type: header-profile-handler
    parameters:
      prefillProfile: prefill
  - type: prefix-based-pd-decider
    parameters:
      nonCachedTokens: %d
%sschedulingProfiles:
  - name: prefill
    plugins:
      - pluginRef: prefill-filter
      - pluginRef: active-request-scorer
      - pluginRef: max-score-picker
  - name: decode
    plugins:
      - pluginRef: decode-filter
      - pluginRef: prefix-cache-scorer
        weight: 2
      - pluginRef: active-request-scorer
      - pluginRef: max-score-picker
dataLayer:
  discovery:
    endpoints:
      pluginRef: file-disc
flowControl:
  defaultRequestTTL: 60s
  saturationDetector:
    pluginRef: pd-saturation
%s`, endpoints, benchNonCachedTokens, benchDetectors(sc), indentBy(arm.config, "  "))
	return `log_level: 0
server:
  secure_serving: false
  metrics_port: 0
  shutdown_timeout: 5s
pipeline:
  kv_connector: kv-nixl
  steps:
    - type: render
      params:
        address: "http://127.0.0.1:1"
    - type: conditional-decode
      params:
        prompt_token_parity: "off"
    - type: prefill
    - type: decode
      params:
        prompt_token_parity: "off"
epp:
  pool_name: pool
  allow_experimental_plugins: true
  config_text: |
` + indent(epp) + "\n"
}

// benchDetectors declares the saturation detector the scenario gates on, named pd-saturation.
func benchDetectors(sc benchScenario) string {
	if sc.utilization {
		return fmt.Sprintf(`  - name: pd-saturation
    type: utilization-detector
    parameters:
      queueDepthThreshold: %d
      metricsStalenessThreshold: 1s
`, sc.utilizationQueue)
	}
	return fmt.Sprintf(`  - name: prefill-concurrency
    type: concurrency-detector
    parameters:
      maxConcurrency: %d
  - name: decode-concurrency
    type: concurrency-detector
    parameters:
      maxConcurrency: %d
  - name: pd-saturation
    type: max-saturation-detector
    parameters:
      detectors: [prefill-concurrency, decode-concurrency]
      stages:
        prefill-concurrency: [prefill]
        decode-concurrency: [decode]
`, sc.prefillLimit, sc.decodeLimit)
}

func indentBy(s, pad string) string {
	if s == "" {
		return ""
	}
	return pad + strings.ReplaceAll(strings.TrimRight(s, "\n"), "\n", "\n"+pad) + "\n"
}

// sendStreaming sends one streaming completion and measures the time to the first token and the mean time between
// later tokens.
func sendStreaming(ctx context.Context, client *http.Client, url string, prompt []uint32, output int) (int, time.Duration, time.Duration) {
	body, _ := json.Marshal(map[string]any{"model": benchModel, "prompt": prompt, "max_tokens": output, "stream": true})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url+"/v1/completions", bytes.NewReader(body))
	if err != nil {
		return 0, 0, 0
	}
	req.Header.Set("Content-Type", "application/json")
	start := time.Now()
	resp, err := client.Do(req)
	if err != nil {
		return 0, 0, 0
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		_, _ = io.Copy(io.Discard, resp.Body)
		return resp.StatusCode, 0, 0
	}
	var first, last time.Time
	tokens := 0
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 64*1024), 1<<20)
	for sc.Scan() {
		line := sc.Bytes()
		if !bytes.HasPrefix(line, []byte("data: {")) || !bytes.Contains(line, []byte(`"text":"x"`)) {
			continue
		}
		now := time.Now()
		if tokens == 0 {
			first = now
		}
		last = now
		tokens++
	}
	if tokens == 0 {
		return -1, 0, 0
	}
	var tpot time.Duration
	if tokens > 1 {
		tpot = last.Sub(first) / time.Duration(tokens-1)
	}
	return resp.StatusCode, first.Sub(start), tpot
}

func runBenchOnce(t *testing.T, sc benchScenario, arm benchArm, n int, seed uint64) runStats {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	prefillSeqs := 64
	if sc.utilization {
		prefillSeqs = sc.prefillLimit
	}
	prefillEngine := newSimEngine(2*time.Millisecond, sc.prefillPerToken, 4096, prefillSeqs, 0)
	pods := make([]benchPod, 0, 1+sc.decodePods)
	pods = append(pods, benchPod{name: "prefill-0", role: "prefill", addr: startSimPod(ctx, t, prefillEngine, true)})
	decodeEngines := make([]*simEngine, sc.decodePods)
	decodePool := &poolGauge{}
	for i := range decodeEngines {
		decodeEngines[i] = newSimEngine(4*time.Millisecond, 20*time.Microsecond, 512, sc.decodeSeqs, sc.decodeCacheBlk)
		decodeEngines[i].pool = decodePool
		pods = append(pods, benchPod{name: fmt.Sprintf("decode-%d", i), role: "decode",
			addr: startSimPod(ctx, t, decodeEngines[i], false)})
	}
	cfg, err := loadConfig(writeConfig(t, benchRouterConfig(writeRoleEndpoints(t, pods), sc, arm)))
	require.NoError(t, err)
	url, stop := startRouter(t, cfg)
	defer func() { require.NoError(t, stop()) }()

	before := decodeOnlyCounts(t)
	client := &http.Client{Transport: &http.Transport{MaxIdleConns: 2048, MaxIdleConnsPerHost: 2048}, Timeout: 3 * time.Minute}
	defer client.CloseIdleConnections()

	workload := genWorkload(sc, n, seed)
	results := make([]benchResult, len(workload))
	var wg sync.WaitGroup
	begin := time.Now()
	for i, r := range workload {
		if d := time.Until(begin.Add(r.at)); d > 0 {
			time.Sleep(d)
		}
		wg.Go(func() {
			status, ttft, tpot := sendStreaming(ctx, client, url, r.prompt, sc.output)
			results[i] = benchResult{class: r.class, status: status, ttft: ttft, tpot: tpot}
		})
	}
	wg.Wait()
	makespan := time.Since(begin)
	after := decodeOnlyCounts(t)

	st := runStats{ttft: map[string][2]float64{}, decodeLimit: sc.decodePods * sc.decodeLimit}
	byClass := map[string][]float64{}
	var tpots []float64
	ok := 0
	for _, r := range results {
		switch r.status {
		case http.StatusOK:
			ok++
			byClass[r.class] = append(byClass[r.class], float64(r.ttft)/float64(time.Millisecond))
			if r.tpot > 0 {
				tpots = append(tpots, float64(r.tpot)/float64(time.Millisecond))
			}
		case http.StatusTooManyRequests, http.StatusServiceUnavailable:
			st.rejected++
		default:
			st.failed++
		}
	}
	for class, v := range byClass {
		sort.Float64s(v)
		st.ttft[class] = [2]float64{percentile(v, 0.5), percentile(v, 0.99)}
	}
	sort.Float64s(tpots)
	st.tpotP50 = percentile(tpots, 0.5)
	st.throughput = float64(ok) / makespan.Seconds()
	st.peakDecode = decodePool.peakValue()
	for _, e := range decodeEngines {
		e.mu.Lock()
		st.localPF += e.localPrefill
		e.mu.Unlock()
	}
	st.doServed = after["served"] - before["served"]
	st.doMiss = after["miss"] - before["miss"]
	st.doRejected = after["rejected"] - before["rejected"]
	return st
}

// spread formats the median of v followed by its range over the runs, as "median [min-max]".
func spread(v []float64, format string) string {
	v = slices.DeleteFunc(slices.Clone(v), math.IsNaN)
	if len(v) == 0 {
		return "n/a"
	}
	if len(v) == 1 {
		return fmt.Sprintf(format, v[0])
	}
	return fmt.Sprintf(format+" ["+format+"-"+format+"]", median(v), slices.Min(v), slices.Max(v))
}

func median(v []float64) float64 {
	v = slices.DeleteFunc(slices.Clone(v), math.IsNaN)
	if len(v) == 0 {
		return math.NaN()
	}
	sort.Float64s(v)
	if len(v)%2 == 1 {
		return v[len(v)/2]
	}
	return (v[len(v)/2-1] + v[len(v)/2]) / 2
}

func envInt(name string, def int) int {
	if v, err := strconv.Atoi(os.Getenv(name)); err == nil && v > 0 {
		return v
	}
	return def
}

func envSet(name string) map[string]bool {
	v := os.Getenv(name)
	if v == "" {
		return nil
	}
	set := map[string]bool{}
	for _, s := range strings.Split(v, ",") {
		set[strings.TrimSpace(s)] = true
	}
	return set
}

func TestDecodeOnlyAdmissionBench(t *testing.T) {
	reps, n := envInt("DOA_REPS", 5), envInt("DOA_REQUESTS", 400)
	scenarios, armSet := envSet("DOA_SCENARIOS"), envSet("DOA_ARMS")
	var arms []benchArm
	for _, arm := range benchArms {
		if armSet == nil || armSet[arm.name] {
			arms = append(arms, arm)
		}
	}
	var report strings.Builder
	fmt.Fprintf(&report, "decodeOnlyAdmission benchmark: %d runs per cell, interleaved across arms; run i of every arm "+
		"replays the same workload. A cell reads median [min-max] over runs, counts read the median. TTFT in ms "+
		"(p50 / p99) by request class; TPOT p50 in ms over all streams; peak decode in-flight is the highest number of "+
		"sequences running or waiting on all decode pods at once.\n", reps)
	for _, sc := range benchScenarios {
		if scenarios != nil && !scenarios[sc.name] {
			continue
		}
		requests := n
		if sc.requests > 0 {
			requests = sc.requests
		}
		gate := fmt.Sprintf("prefill limit %d, decode limit %dx%d", sc.prefillLimit, sc.decodePods, sc.decodeLimit)
		if sc.utilization {
			gate = fmt.Sprintf("utilization-detector queueDepthThreshold %d, prefill engine seqs %d", sc.utilizationQueue, sc.prefillLimit)
		}
		fmt.Fprintf(&report, "\n### %s (%d requests per run, rate %.0f/s, shared-prefix rate %.0f%%, output %d, %s, %d decode pods, decode engine seqs %d)\n\n",
			sc.name, requests, sc.rate, sc.hitRate*100, sc.output, gate, sc.decodePods, sc.decodeSeqs)

		runs := map[string][]runStats{}
		for rep := range reps {
			for _, arm := range arms {
				st := runBenchOnce(t, sc, arm, requests, uint64(rep+1))
				t.Logf("%s %s rep %d: %+v", sc.name, arm.name, rep, st)
				runs[arm.name] = append(runs[arm.name], st)
			}
		}
		values := func(arm string, f func(runStats) float64) []float64 {
			v := make([]float64, len(runs[arm]))
			for i, r := range runs[arm] {
				v[i] = f(r)
			}
			return v
		}
		p50 := func(class string) func(runStats) float64 {
			return func(r runStats) float64 { return valueOr(r.ttft, class, 0) }
		}
		p99 := func(class string) func(runStats) float64 {
			return func(r runStats) float64 { return valueOr(r.ttft, class, 1) }
		}
		classes := []string{classShort, classShared, classSharedLong, classFull}

		report.WriteString("| arm | TTFT short | TTFT shared | TTFT shared>cap | TTFT full | TPOT p50 | req/s | 429/503 | other errors | peak decode in-flight / engine seqs | decode-only served / miss | decode local-prefill tokens |\n")
		report.WriteString("|---|---|---|---|---|---|---|---|---|---|---|---|\n")
		for _, arm := range arms {
			col := func(f func(runStats) float64) float64 { return median(values(arm.name, f)) }
			ttft := func(class string) string {
				if math.IsNaN(median(values(arm.name, p50(class)))) {
					return "n/a"
				}
				return spread(values(arm.name, p50(class)), "%.0f") + " / " + spread(values(arm.name, p99(class)), "%.0f")
			}
			fmt.Fprintf(&report, "| %s | %s | %s | %s | %s | %s | %s | %.0f | %.0f | %.0f / %d | %.0f / %.0f | %.0f |\n",
				arm.name, ttft(classShort), ttft(classShared), ttft(classSharedLong), ttft(classFull),
				spread(values(arm.name, func(r runStats) float64 { return r.tpotP50 }), "%.1f"),
				spread(values(arm.name, func(r runStats) float64 { return r.throughput }), "%.1f"),
				col(func(r runStats) float64 { return float64(r.rejected) }),
				col(func(r runStats) float64 { return float64(r.failed) }),
				col(func(r runStats) float64 { return float64(r.peakDecode) }), sc.decodePods*sc.decodeSeqs,
				col(func(r runStats) float64 { return r.doServed }),
				col(func(r runStats) float64 { return r.doMiss }),
				col(func(r runStats) float64 { return float64(r.localPF) }))
		}

		if _, ok := runs["off"]; !ok {
			continue
		}
		// paired returns, per run, the arm's value minus the off arm's on the same workload.
		paired := func(arm string, f func(runStats) float64) []float64 {
			off, on := values("off", f), values(arm, f)
			d := make([]float64, len(on))
			for i := range on {
				d[i] = on[i] - off[i]
			}
			return d
		}
		report.WriteString("\nPaired difference from off, same workload per run, median [min-max] (ms; req/s):\n\n")
		report.WriteString("| arm | Δ TTFT p50 short | Δ shared | Δ shared>cap | Δ full | Δ TTFT p99 short | Δ shared | Δ shared>cap | Δ full | Δ TPOT p50 | Δ req/s |\n")
		report.WriteString("|---|---|---|---|---|---|---|---|---|---|---|\n")
		for _, arm := range arms {
			if arm.name == "off" {
				continue
			}
			cells := make([]string, 0, 1+len(classes)*2+2)
			cells = append(cells, arm.name)
			for _, q := range []func(string) func(runStats) float64{p50, p99} {
				for _, class := range classes {
					cells = append(cells, spread(paired(arm.name, q(class)), "%+.0f"))
				}
			}
			cells = append(cells,
				spread(paired(arm.name, func(r runStats) float64 { return r.tpotP50 }), "%+.1f"),
				spread(paired(arm.name, func(r runStats) float64 { return r.throughput }), "%+.1f"))
			report.WriteString("| " + strings.Join(cells, " | ") + " |\n")
		}
	}
	t.Log("\n" + report.String())
	if out := os.Getenv("DOA_OUT"); out != "" {
		require.NoError(t, os.WriteFile(out, []byte(report.String()), 0o600))
	}
}

func valueOr(m map[string][2]float64, class string, i int) float64 {
	v, ok := m[class]
	if !ok {
		return math.NaN()
	}
	return v[i]
}
