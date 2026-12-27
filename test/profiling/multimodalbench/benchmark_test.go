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

package multimodalbench

import (
	"bytes"
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/test/profiling/internal/cputime"
)

func TestMultimodalTopologies(t *testing.T) {
	body := buildMultimodalChatBody(64 << 10)
	modes := []struct {
		mode         routingMode
		wantRenders  int64
		wantPrefills int64
	}{
		{mode: modePassthrough},
		{mode: modeDecode},
		{mode: modeDisaggPD, wantPrefills: 1},
		{mode: modeRenderDecode, wantRenders: 1},
	}
	topologies := []topologyKind{topologyExtProc, topologyLinked}

	for _, mc := range modes {
		for _, topo := range topologies {
			name := string(mc.mode) + "_" + string(topo)
			t.Run(name, func(t *testing.T) {
				h := startHarness(t, topo, mc.mode)
				ttft, total, err := doStreamingRequest(t.Context(), h.client, h.baseURL, body)
				if err != nil {
					t.Fatalf("request failed: %v", err)
				}
				if ttft <= 0 || total < ttft {
					t.Fatalf("invalid timings: ttft=%v total=%v", ttft, total)
				}
				if got := h.stats.renderHits.Load(); got != mc.wantRenders {
					t.Fatalf("render hits: got %d want %d", got, mc.wantRenders)
				}
				if got := h.stats.prefillHits.Load(); got != mc.wantPrefills {
					t.Fatalf("prefill hits: got %d want %d", got, mc.wantPrefills)
				}
				if got := h.stats.decodeHits.Load(); got != 1 {
					t.Fatalf("decode hits: got %d want 1", got)
				}
				if got := h.stats.lastBytes.Load(); got < int64(len(body)) {
					t.Fatalf("worker received truncated body: got %d bytes, input was %d", got, len(body))
				}
			})
		}
	}
}

func TestStreamedChatTopologies(t *testing.T) {
	const contentChunks = 8
	body := buildChatBody(4 << 10)
	for _, mode := range []routingMode{modePassthrough, modeDecode} {
		for _, topo := range []topologyKind{topologyExtProc, topologyLinked} {
			t.Run(string(mode)+"_"+string(topo), func(t *testing.T) {
				h := startHarness(t, topo, mode)
				h.stats.contentChunks.Store(contentChunks)
				resp, err := h.client.Post(h.baseURL+reqcommon.PathChatCompletions, "application/json", bytes.NewReader(body))
				if err != nil {
					t.Fatalf("request failed: %v", err)
				}
				defer func() { _ = resp.Body.Close() }()
				got, err := io.ReadAll(resp.Body)
				if err != nil {
					t.Fatalf("read response: %v", err)
				}
				if resp.StatusCode != http.StatusOK {
					t.Fatalf("status: got %d want %d: %s", resp.StatusCode, http.StatusOK, got)
				}
				// The content chunks arrive in order, then the usage chunk and
				// the [DONE] line; the body reaches the client byte for byte.
				want := strings.Repeat(sseChunk1, contentChunks) + sseChunk2 + sseDone
				if string(got) != want {
					t.Fatalf("unexpected SSE stream:\ngot:  %q\nwant: %q", got, want)
				}
			})
		}
	}
}

func TestRunStreamedChatsReturnsFirstError(t *testing.T) {
	const n, failAt = 1000, 10
	var seen atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		if seen.Add(1) == failAt {
			http.Error(w, "planted failure", http.StatusInternalServerError)
			return
		}
		_, _ = io.WriteString(w, sseChunk1+sseDone)
	}))
	defer srv.Close()

	h := &benchHarness{client: srv.Client(), baseURL: srv.URL}
	_, err := runStreamedChats(t.Context(), h, nil, n, 16)
	if err == nil || !strings.Contains(err.Error(), "planted failure") {
		t.Fatalf("error: got %v, want the planted failure", err)
	}
	if got := seen.Load(); got >= n {
		t.Fatalf("requests after the failure were not canceled: %d of %d sent", got, n)
	}
}

// BenchmarkMultimodalRequest compares ext_proc against in-process linked routing
// on 1 MiB, 16 MiB, and 64 MiB multimodal JSON payloads, reporting TTFT,
// process CPU time, and heap allocations per request, and the live heap while
// the worker holds one more, untimed request.
func BenchmarkMultimodalRequest(b *testing.B) {
	forEachMultimodalCase(b, func(b *testing.B, h *benchHarness, body []byte) {
		// Warm up TCP/gRPC connections before timing.
		if _, _, err := doStreamingRequest(context.Background(), h.client, h.baseURL, body); err != nil {
			b.Fatalf("warmup request: %v", err)
		}

		var totalTTFT time.Duration
		b.ReportAllocs()
		cpuStart, cpuOK := cputime.Process()
		b.ResetTimer()

		for b.Loop() {
			ttft, _, err := doStreamingRequest(context.Background(), h.client, h.baseURL, body)
			if err != nil {
				b.Fatalf("request failed: %v", err)
			}
			totalTTFT += ttft
		}

		b.StopTimer()
		cpuEnd, _ := cputime.Process()

		if b.N > 0 {
			b.ReportMetric(float64(totalTTFT.Microseconds())/1000.0/float64(b.N), "ttft-ms/op")
			if cpuOK {
				b.ReportMetric(float64((cpuEnd-cpuStart).Microseconds())/1000.0/float64(b.N), "cpu-ms/op")
			}
		}
		b.ReportMetric(liveHeapMiB(b, h, body), "live-heap-MiB")
	})
}

// BenchmarkMultimodalConcurrent sends the requests of BenchmarkMultimodalRequest
// 8 at a time, reporting median and p99 TTFT and process CPU time and heap
// allocations per request.
func BenchmarkMultimodalConcurrent(b *testing.B) {
	forEachMultimodalCase(b, func(b *testing.B, h *benchHarness, body []byte) {
		benchmarkConcurrent(b, h, body, 8)
	})
}

// forEachMultimodalCase runs run for each pipeline, payload size and topology.
func forEachMultimodalCase(b *testing.B, run func(b *testing.B, h *benchHarness, body []byte)) {
	sizes := []struct {
		name  string
		bytes int
	}{
		{name: "1MiB", bytes: 1 << 20},
		{name: "16MiB", bytes: 16 << 20},
		{name: "64MiB", bytes: 64 << 20},
	}
	if testing.Short() {
		sizes = sizes[:1]
	}

	for _, mode := range allModes {
		for _, sz := range sizes {
			body := buildMultimodalChatBody(sz.bytes)
			for _, topo := range []topologyKind{topologyExtProc, topologyLinked} {
				b.Run(string(mode)+"/"+sz.name+"/"+string(topo), func(b *testing.B) {
					run(b, startHarness(b, topo, mode), body)
				})
			}
		}
	}
}

// liveHeapMiB sends one untimed request and returns the live heap above the
// idle baseline, sampled after a GC each time the worker has read a request
// body and before it answers. With several calls per request (render, prefill
// and decode), it returns the largest sample.
func liveHeapMiB(b *testing.B, h *benchHarness, body []byte) float64 {
	b.Helper()
	var base runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&base)

	var mu sync.Mutex
	var peak uint64
	sample := func() {
		var m runtime.MemStats
		runtime.GC()
		runtime.ReadMemStats(&m)
		mu.Lock()
		peak = max(peak, m.HeapAlloc)
		mu.Unlock()
	}
	h.stats.onBody.Store(&sample)
	defer h.stats.onBody.Store(nil)
	if _, _, err := doStreamingRequest(context.Background(), h.client, h.baseURL, body); err != nil {
		b.Fatalf("live heap request: %v", err)
	}

	mu.Lock()
	defer mu.Unlock()
	if peak <= base.HeapAlloc {
		return 0
	}
	return float64(peak-base.HeapAlloc) / (1 << 20)
}

// BenchmarkStreamedChatRequest compares ext_proc against in-process linked
// routing on 4 KiB chat requests with a response of 128 content chunks, 16
// requests at a time, reporting median and p99 TTFT and process CPU time per
// request.
func BenchmarkStreamedChatRequest(b *testing.B) {
	const (
		contentChunks = 128
		concurrency   = 16
	)
	body := buildChatBody(4 << 10)

	for _, mode := range []routingMode{modePassthrough, modeDecode} {
		for _, topo := range []topologyKind{topologyExtProc, topologyLinked} {
			b.Run(string(mode)+"/"+string(topo), func(b *testing.B) {
				h := startHarness(b, topo, mode)
				h.stats.contentChunks.Store(contentChunks)
				benchmarkConcurrent(b, h, body, concurrency)
			})
		}
	}
}

// benchmarkConcurrent sends b.N requests, at most concurrency at a time, and
// reports their median and p99 TTFT and the process CPU time and heap
// allocations of each.
func benchmarkConcurrent(b *testing.B, h *benchHarness, body []byte, concurrency int) {
	b.Helper()
	// Warm up TCP/gRPC connections before timing.
	if _, err := runStreamedChats(b.Context(), h, body, concurrency, concurrency); err != nil {
		b.Fatalf("warmup requests: %v", err)
	}

	b.ReportAllocs()
	cpuStart, cpuOK := cputime.Process()
	b.ResetTimer()
	ttfts, err := runStreamedChats(b.Context(), h, body, b.N, concurrency)
	b.StopTimer()
	cpuEnd, _ := cputime.Process()
	if err != nil {
		b.Fatalf("request failed: %v", err)
	}

	slices.Sort(ttfts)
	b.ReportMetric(ms(ttfts[len(ttfts)/2]), "ttft-p50-ms")
	b.ReportMetric(ms(ttfts[(len(ttfts)*99-1)/100]), "ttft-p99-ms")
	if cpuOK {
		b.ReportMetric(ms(cpuEnd-cpuStart)/float64(b.N), "cpu-ms/op")
	}
}

func ms(d time.Duration) float64 { return float64(d.Microseconds()) / 1000.0 }

// runStreamedChats sends n requests, at most concurrency at a time, and returns
// the TTFT of each one. The first failure cancels the requests in flight, stops
// the dispatch, and is the error returned.
func runStreamedChats(parent context.Context, h *benchHarness, body []byte, n, concurrency int) ([]time.Duration, error) {
	ttfts := make([]time.Duration, n)
	next := make(chan int)
	ctx, cancel := context.WithCancelCause(parent)
	defer cancel(nil)
	var wg sync.WaitGroup
	for range min(n, concurrency) {
		wg.Go(func() {
			for i := range next {
				ttft, _, err := doStreamingRequest(ctx, h.client, h.baseURL, body)
				if err != nil {
					cancel(err)
					return
				}
				ttfts[i] = ttft
			}
		})
	}
dispatch:
	for i := range n {
		select {
		case next <- i:
		case <-ctx.Done():
			break dispatch
		}
	}
	close(next)
	wg.Wait()
	if err := context.Cause(ctx); err != nil {
		return nil, err
	}
	return ttfts, nil
}
