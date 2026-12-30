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

package openai

import (
	"fmt"
	"strings"
	"testing"
)

// Each iteration parses one request and all its SSE frames. The skewed stream
// emits only the first prompt's output until its final frame.
func BenchmarkBatchPrefill(b *testing.B) {
	parser := NewOpenAIParser()
	headers := map[string]string{":path": "/v1/completions"}
	responseHeaders := map[string]string{"content-type": "text/event-stream"}
	for _, tc := range []struct {
		name            string
		prompts, frames int
		skew            bool
	}{
		{"single", 1, 32, false},
		{"batch_8", 8, 32, false},
		{"batch_130", 130, 130, false},
		{"long_decode", 8, 4096, false},
		{"late_prompt", 2, 4096, true},
	} {
		b.Run(tc.name, func(b *testing.B) {
			body := []byte(`{"prompt":[` + strings.Repeat(`"x",`, tc.prompts-1) + `"y"],"stream":true}`)
			frames := make([][]byte, tc.frames)
			for i := range frames {
				index := i % tc.prompts
				if tc.skew && i < tc.frames-1 {
					index = 0
				}
				frames[i] = []byte(fmt.Sprintf(`data: {"id":"cmpl-123","object":"text_completion","choices":[{"index":%d,"text":" token","finish_reason":null}]}`+"\n\n", index))
			}
			ctx := b.Context()
			b.ReportAllocs()
			for b.Loop() {
				r, err := parser.ParseRequest(ctx, body, headers)
				if err != nil {
					b.Fatal(err)
				}
				observe := r.ObserveBatchPrefill
				for _, frame := range frames {
					if observe != nil && observe(frame) {
						observe = nil
					}
					if _, err := parser.ParseResponse(ctx, frame, responseHeaders, false); err != nil {
						b.Fatal(err)
					}
				}
				if observe != nil {
					b.Fatal("incomplete batch")
				}
			}
		})
	}
}
