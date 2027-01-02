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

package p2p

import (
	"fmt"
	"testing"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

func BenchmarkSetBatchLoads(b *testing.B) {
	for _, changing := range []int{0, 1, 16, 32} {
		b.Run(fmt.Sprintf("changing=%d", changing), func(b *testing.B) {
			syncer := newP2PSyncer(b.Context(), "p2p", "a", "", "", time.Hour, time.Minute)
			loads := newLoads()
			ids := make([]string, 32)
			for i := range ids {
				ids[i] = fmt.Sprintf("vortex/backend-rank-%d", i)
				loads.set(ids[i], int64(i+1))
			}
			spec := loads.spec()
			if failures := syncer.SetBatch(b.Context(), spec, ids, 0); len(failures) > 0 {
				b.Fatal(failures)
			}
			var offset int64
			b.ReportAllocs()
			for b.Loop() {
				if changing > 0 {
					b.StopTimer()
					offset = 32 - offset
					for i, id := range ids[:changing] {
						loads.set(id, int64(i+1)+offset)
					}
					b.StartTimer()
				}
				if failures := syncer.SetBatch(b.Context(), spec, ids, 0); len(failures) > 0 {
					b.Fatal(failures)
				}
			}
		})
	}
}

func BenchmarkSetBatchPrefixV1(b *testing.B) {
	s := newP2PSyncer(b.Context(), "p2p", "a", "", "", time.Hour, time.Minute)
	hashes := make([]uint64, 62500)
	for i := range hashes {
		hashes[i] = uint64(i+1) * 0x9e3779b97f4a7c15
	}
	window := &attrprefix.PrefixHashSet{Prompts: [][]uint64{hashes}}
	spec := fwkdl.CrossReplicaSpec{StateKey: "approx-prefix:default", Read: func(string) fwkdl.Cloneable { return window }}
	ids := []string{testEndpointID}
	b.ReportAllocs()
	for b.Loop() {
		window.Base++
		if failures := s.SetBatch(b.Context(), spec, ids, 0); len(failures) > 0 {
			b.Fatal(failures)
		}
	}
}
