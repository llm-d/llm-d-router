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
	"syscall"
	"testing"
	"time"
)

func processCPUTime() time.Duration {
	var ru syscall.Rusage
	if err := syscall.Getrusage(syscall.RUSAGE_SELF, &ru); err != nil {
		return 0
	}
	user := time.Duration(ru.Utime.Sec)*time.Second + time.Duration(ru.Utime.Usec)*time.Microsecond
	sys := time.Duration(ru.Stime.Sec)*time.Second + time.Duration(ru.Stime.Usec)*time.Microsecond
	return user + sys
}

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
// process CPU time, heap allocations, and peak live heap per request.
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

					runtime.GC()
					runtime.GC()
					var baseMem runtime.MemStats
					runtime.ReadMemStats(&baseMem)

					var totalTTFT time.Duration
					b.ReportAllocs()
					cpuStart := processCPUTime()
					b.ResetTimer()

					for b.Loop() {
						ttft, _, err := doStreamingRequest(context.Background(), h.client, h.baseURL, body)
						if err != nil {
							b.Fatalf("request failed: %v", err)
						}
						totalTTFT += ttft
					}

					b.StopTimer()
					cpuElapsed := processCPUTime() - cpuStart
					var endMem runtime.MemStats
					runtime.ReadMemStats(&endMem)

					if b.N > 0 {
						b.ReportMetric(float64(totalTTFT.Microseconds())/1000.0/float64(b.N), "ttft-ms/op")
						b.ReportMetric(float64(cpuElapsed.Microseconds())/1000.0/float64(b.N), "cpu-ms/op")
					}
					var heapDelta float64
					if endMem.HeapInuse > baseMem.HeapInuse {
						heapDelta = float64(endMem.HeapInuse-baseMem.HeapInuse) / (1 << 20)
					}
					b.ReportMetric(heapDelta, "heap-inuse-MiB")
				})
			}
		}
	}
}
