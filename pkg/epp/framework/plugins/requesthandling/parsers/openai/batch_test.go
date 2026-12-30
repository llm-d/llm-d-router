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

	"github.com/stretchr/testify/require"
)

func completionFrame(index int) []byte {
	return []byte(fmt.Sprintf(`data: {"choices":[{"index":%d,"text":"x"}]}`+"\n\n", index))
}

func TestBatchPrefill(t *testing.T) {
	parser := NewOpenAIParser()
	headers := map[string]string{":path": "/v1/completions"}
	for _, tc := range []struct {
		name, body string
		indices    []int
	}{
		{"strings", `{"prompt":["a","b","c"],"stream":true}`, []int{2, 2, 0, 2, 1}},
		{"tokens", `{"prompt":[[1,2],[3]],"stream":true,"n":2}`, []int{4, 3, 2, 3, 1}},
		{"multiple_samples", `{"prompt":["a","b","c"],"stream":true,"n":3}`, []int{0, 1, 2, 8, 6, 4}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, err := parser.ParseRequest(t.Context(), []byte(tc.body), headers)
			require.NoError(t, err)
			require.NotNil(t, r.ObserveBatchPrefill)
			for i, index := range tc.indices {
				require.Equal(t, i == len(tc.indices)-1, r.ObserveBatchPrefill(completionFrame(index)), "frame %d", i)
			}
		})
	}
}

func TestBatchPrefillLarge(t *testing.T) {
	body := `{"prompt":[` + strings.Repeat(`"a",`, 129) + `"b"],"stream":true}`
	r, err := NewOpenAIParser().ParseRequest(t.Context(), []byte(body), map[string]string{":path": "/v1/completions"})
	require.NoError(t, err)
	for i := 129; i >= 0; i-- {
		if i != 64 {
			require.False(t, r.ObserveBatchPrefill(completionFrame(i)))
		}
	}
	require.False(t, r.ObserveBatchPrefill(completionFrame(128)))
	require.True(t, r.ObserveBatchPrefill(completionFrame(64)))
}

func TestBatchPrefillFrames(t *testing.T) {
	r, err := NewOpenAIParser().ParseRequest(t.Context(), []byte(`{"prompt":["a","b","c"],"stream":true}`), map[string]string{":path": "/v1/completions"})
	require.NoError(t, err)
	observe := r.ObserveBatchPrefill
	require.NotNil(t, observe)
	require.False(t, observe([]byte(`: ping
data: {"choices":[{"index":0,"text":"x"}]} trailing
data: {"choices":[{"index":0,"text":""},{"index":-1,"text":"x"},{"index":0.2,"text":"x"},{"index":null,"text":"x"},{"text":"x"},{"index":999999999999999999999,"text":"x"}]}
data: {"usage":{"completion_tokens":1},"choices":[]}
data: [DONE]
`)))
	require.False(t, observe([]byte(`data:{"choices":[{"index":1,"text":"y"},{"index":2,"text":"","finish_reason":"stop"}]}
`)))
	require.True(t, observe([]byte(`data: {"choices":[]}
data: {"cho\u0069ces":[{"ind\u0065x":0,"text":"z"}]}
`)))
}

func TestBatchPrefillScope(t *testing.T) {
	for _, tc := range []struct {
		name, body string
		pending    bool
	}{
		{"one_prompt", `{"prompt":"x","stream":true,"n":3}`, false},
		{"one_token_sequence", `{"prompt":[1,2],"stream":true}`, false},
		{"non_stream", `{"prompt":["a","b"]}`, false},
		{"echo", `{"prompt":["a","b"],"stream":true,"echo":true}`, true},
		{"mixed_embeds", `{"prompt":["short","long"],"prompt_embeds":["AA=="],"stream":true}`, true},
		{"one_text_and_embeds", `{"prompt":"short","prompt_embeds":"AA==","stream":true}`, true},
		{"embeds_only", `{"prompt_embeds":["AA==","AQ=="],"stream":true}`, true},
		{"null_embeds", `{"prompt":"short","prompt_embeds":null,"stream":true}`, false},
		{"invalid_n", `{"prompt":["a","b"],"stream":true,"n":0}`, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, err := NewOpenAIParser().ParseRequest(t.Context(), []byte(tc.body), map[string]string{":path": "/v1/completions"})
			require.NoError(t, err)
			require.Equal(t, tc.pending, r.ObserveBatchPrefill != nil)
			if tc.pending {
				require.False(t, r.ObserveBatchPrefill(append(completionFrame(0), completionFrame(1)...)))
			}
		})
	}
}
