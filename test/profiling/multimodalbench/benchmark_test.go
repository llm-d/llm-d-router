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
	"context"
	"runtime"
	"sync"
	"testing"
	"time"
)

func TestMultimodalTopologies(t *testing.T) {
	body := buildMultimodalChatBody(64 << 10)
	modes := []struct {
		mode         routingMode
		wantPrefills int64
	}{
		{mode: modePassthrough, wantPrefills: 0},
		{mode: modeDecode, wantPrefills: 0},
		{mode: modeDisaggPD, wantPrefills: 1},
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

// BenchmarkMultimodalRequest compares ext_proc against in-process linked routing
// on 1 MiB, 16 MiB, and 64 MiB multimodal JSON payloads, reporting TTFT,
// process CPU time, and heap allocations per request, and the live heap while
// the worker holds one more, untimed request.
func BenchmarkMultimodalRequest(b *testing.B) {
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

	modes := []routingMode{modePassthrough, modeDecode, modeDisaggPD}
	topologies := []topologyKind{topologyExtProc, topologyLinked}

	for _, mode := range modes {
		for _, sz := range sizes {
			body := buildMultimodalChatBody(sz.bytes)
			for _, topo := range topologies {
				name := string(mode) + "/" + sz.name + "/" + string(topo)
				b.Run(name, func(b *testing.B) {
					h := startHarness(b, topo, mode)

					// Warm up TCP/gRPC connections before timing.
					if _, _, err := doStreamingRequest(context.Background(), h.client, h.baseURL, body); err != nil {
						b.Fatalf("warmup request: %v", err)
					}

					var totalTTFT time.Duration
					b.ReportAllocs()
					cpuStart, cpuOK := processCPUTime()
					b.ResetTimer()

					for b.Loop() {
						ttft, _, err := doStreamingRequest(context.Background(), h.client, h.baseURL, body)
						if err != nil {
							b.Fatalf("request failed: %v", err)
						}
						totalTTFT += ttft
					}

					b.StopTimer()
					cpuEnd, _ := processCPUTime()

					if b.N > 0 {
						b.ReportMetric(float64(totalTTFT.Microseconds())/1000.0/float64(b.N), "ttft-ms/op")
						if cpuOK {
							b.ReportMetric(float64((cpuEnd-cpuStart).Microseconds())/1000.0/float64(b.N), "cpu-ms/op")
						}
					}
					b.ReportMetric(liveHeapMiB(b, h, body), "live-heap-MiB")
				})
			}
		}
	}
}

// liveHeapMiB sends one untimed request and returns the live heap above the
// idle baseline, sampled after a GC each time the worker has read a request
// body and before it answers. With several worker calls per request (prefill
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
