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

package approximateprefix

import (
	"fmt"
	"strings"
	"testing"

	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
)

func newBenchClassifier(b *testing.B, numPods int, promptBytes int) (*dataProducer, *fwksched.InferenceRequest) {
	b.Helper()
	p, err := newDataProducer(b.Context(), "bench-classify", classifyConfig(), classifyHandle(b))
	if err != nil {
		b.Fatal(err)
	}
	if err := p.recordTokenBackend(map[string]string{"backend": tokenproducer.BackendEstimate}); err != nil {
		b.Fatal(err)
	}
	p.observeClassification(benchBlockSize)
	req := chatRequest("bench-model", strings.Repeat("abcdefgh", promptBytes/8), "")
	hashes, _, err := p.classificationHashes(b.Context(), p.estimator.Load(), req, benchBlockSize)
	if err != nil {
		b.Fatal(err)
	}
	pods, _ := benchPods(numPods)
	for _, s := range pods {
		p.indexerInst.Add(hashes[0], s)
	}
	return p, req
}

// BenchmarkClassifyRequestHeader measures the admission-time estimate, hash,
// and pool-wide match for prompts below and above the default block cap.
func BenchmarkClassifyRequestHeader(b *testing.B) {
	for _, kib := range []int{16, 512, 2048, 8192} {
		b.Run(fmt.Sprintf("prompt=%dKiB", kib), func(b *testing.B) {
			p, req := newBenchClassifier(b, 16, kib<<10)
			b.ReportAllocs()
			for b.Loop() {
				if err := p.header.RequestHeader(b.Context(), req); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkClassifyGet measures one read of the published attribute, which a
// consumer may repeat while the request waits in flow control.
func BenchmarkClassifyGet(b *testing.B) {
	for _, numPods := range []int{16, 96, 256} {
		b.Run(fmt.Sprintf("pods=%d", numPods), func(b *testing.B) {
			p, req := newBenchClassifier(b, numPods, benchPromptBlocks*benchBlockSize*4)
			if err := p.header.RequestHeader(b.Context(), req); err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			for b.Loop() {
				if _, ok := fwksched.ReadRequestAttribute[CacheClass](req, p.classKey); !ok {
					b.Fatal("class missing")
				}
			}
		})
	}
}
