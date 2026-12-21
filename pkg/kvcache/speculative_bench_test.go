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

package kvcache_test

import (
	"fmt"
	"runtime"
	"testing"
	"time"

	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

func makeSpeculativeKeys(offset uint64, count int) []kvblock.BlockHash {
	keys := make([]kvblock.BlockHash, count)
	for i := range keys {
		keys[i] = kvblock.BlockHash(offset + uint64(i) + 1)
	}
	return keys
}

func makeReqIDs(prefix string, n int) []string {
	ids := make([]string, n)
	for i := range ids {
		ids[i] = fmt.Sprintf("%s-%d", prefix, i)
	}
	return ids
}

func BenchmarkSpeculativeIndexAdd(b *testing.B) {
	for _, numKeys := range []int{64, 512, 3750} {
		keys := makeSpeculativeKeys(0, numKeys)

		b.Run(fmt.Sprintf("mode=Add/keys=%d", numKeys), func(b *testing.B) {
			s := kvcache.NewSpeculativeIndex(time.Hour)
			s.Add(keys, hintPodA)
			b.ReportAllocs()
			for b.Loop() {
				s.Add(keys, hintPodA)
			}
		})

		b.Run(fmt.Sprintf("mode=AddForRequest/keys=%d", numKeys), func(b *testing.B) {
			const poolSize = 4096
			s := kvcache.NewSpeculativeIndex(time.Hour)
			s.AddForRequest("seed", keys, hintPodA)
			reqIDs := makeReqIDs("req", poolSize)
			b.ReportAllocs()
			i := 0
			for b.Loop() {
				if i > 0 && i%poolSize == 0 {
					b.StopTimer()
					s = kvcache.NewSpeculativeIndex(time.Hour)
					s.AddForRequest("seed", keys, hintPodA)
					b.StartTimer()
				}
				s.AddForRequest(reqIDs[i%poolSize], keys, hintPodA)
				i++
			}
		})
	}
}

func BenchmarkSpeculativeIndexRetainedHeap(b *testing.B) {
	const reqsPerGen = 10_000
	const numPrompts = 64
	const numPods = 8

	pods := make([]string, numPods)
	for p := range pods {
		pods[p] = fmt.Sprintf("10.0.0.%d:8080", p+1)
	}
	reqIDsGen0 := makeReqIDs("g0", reqsPerGen)
	reqIDsGen1 := makeReqIDs("g1", reqsPerGen)

	for _, numKeys := range []int{512, 3750} {
		prompts := make([][]kvblock.BlockHash, numPrompts)
		for i := range prompts {
			prompts[i] = makeSpeculativeKeys(uint64(i*numKeys), numKeys)
		}

		for _, tracked := range []bool{false, true} {
			mode := "Add"
			if tracked {
				mode = "AddForRequest"
			}
			b.Run(fmt.Sprintf("workload=shared64/mode=%s/keys=%d", mode, numKeys), func(b *testing.B) {
				for b.Loop() {
					runtime.GC()
					runtime.GC()
					var m0, m1, m2 runtime.MemStats
					runtime.ReadMemStats(&m0)

					s := kvcache.NewSpeculativeIndex(time.Hour)
					for r := range reqsPerGen {
						keys := prompts[r%numPrompts]
						pod := pods[r%numPods]
						if tracked {
							s.AddForRequest(reqIDsGen0[r], keys, pod)
						} else {
							s.Add(keys, pod)
						}
					}
					runtime.GC()
					runtime.GC()
					runtime.ReadMemStats(&m1)

					s.Rotate()
					for r := range reqsPerGen {
						keys := prompts[r%numPrompts]
						pod := pods[r%numPods]
						if tracked {
							s.AddForRequest(reqIDsGen1[r], keys, pod)
						} else {
							s.Add(keys, pod)
						}
					}
					runtime.GC()
					runtime.GC()
					runtime.ReadMemStats(&m2)
					runtime.KeepAlive(s)

					var heap1Gen, heap2Gen float64
					if m1.HeapAlloc > m0.HeapAlloc {
						heap1Gen = float64(m1.HeapAlloc - m0.HeapAlloc)
					}
					if m2.HeapAlloc > m0.HeapAlloc {
						heap2Gen = float64(m2.HeapAlloc - m0.HeapAlloc)
					}
					b.ReportMetric(heap1Gen, "heap_1gen_B")
					b.ReportMetric(heap2Gen, "heap_2gen_B")
				}
			})
		}
	}
}

func BenchmarkSpeculativeIndexRelease(b *testing.B) {
	for _, numKeys := range []int{64, 512, 3750} {
		keys := makeSpeculativeKeys(0, numKeys)

		b.Run(fmt.Sprintf("case=UnknownID/keys=%d", numKeys), func(b *testing.B) {
			s := kvcache.NewSpeculativeIndex(time.Hour)
			for i := range 1000 {
				s.AddForRequest(fmt.Sprintf("live-%d", i), keys, hintPodA)
			}
			b.ReportAllocs()
			for b.Loop() {
				s.Release("unknown-req")
			}
		})

		b.Run(fmt.Sprintf("case=KnownID_Shared/keys=%d", numKeys), func(b *testing.B) {
			const poolSize = 1024
			s := kvcache.NewSpeculativeIndex(time.Hour)
			reqIDs := makeReqIDs("shared", poolSize)
			for i := range poolSize {
				s.AddForRequest(reqIDs[i], keys, hintPodA)
			}
			b.ReportAllocs()
			i := 0
			for b.Loop() {
				if i > 0 && i%poolSize == 0 {
					b.StopTimer()
					s.ResetReleasedLeases()
					b.StartTimer()
				}
				s.Release(reqIDs[i%poolSize])
				i++
			}
		})

		b.Run(fmt.Sprintf("case=KnownID_Unique/keys=%d", numKeys), func(b *testing.B) {
			const poolSize = 256
			s := kvcache.NewSpeculativeIndex(time.Hour)
			reqIDs := makeReqIDs("uniq", poolSize)
			for i := range poolSize {
				reqKeys := makeSpeculativeKeys(uint64(i*numKeys), numKeys)
				s.AddForRequest(reqIDs[i], reqKeys, hintPodA)
			}
			b.ReportAllocs()
			i := 0
			for b.Loop() {
				if i > 0 && i%poolSize == 0 {
					b.StopTimer()
					s.ResetReleasedLeases()
					b.StartTimer()
				}
				s.Release(reqIDs[i%poolSize])
				i++
			}
		})
	}
}
