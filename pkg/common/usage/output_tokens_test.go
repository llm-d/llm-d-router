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

package usage

import "testing"

func TestOutputTokens(t *testing.T) {
	tests := []struct {
		name  string
		block any
		want  int
		ok    bool
	}{
		{name: "chat completion_tokens", block: map[string]any{"prompt_tokens": 12.0, "completion_tokens": 3.0}, want: 3, ok: true},
		{name: "responses output_tokens", block: map[string]any{"input_tokens": 40.0, "output_tokens": 5.0}, want: 5, ok: true},
		{name: "messages output_tokens int", block: map[string]any{"output_tokens": 9}, want: 9, ok: true},
		{name: "string count", block: map[string]any{"completion_tokens": "17"}, want: 17, ok: true},
		{name: "completion_tokens wins over output_tokens", block: map[string]any{"completion_tokens": 3.0, "output_tokens": 99.0}, want: 3, ok: true},
		// A request that generated nothing reports a count, which is not the
		// same as a response that reports none.
		{name: "zero is a measurement", block: map[string]any{"completion_tokens": 0.0}, want: 0, ok: true},
		{name: "prompt only (no output count)", block: map[string]any{"prompt_tokens": 12.0}, ok: false},
		{name: "negative", block: map[string]any{"completion_tokens": -1.0}, ok: false},
		{name: "non-integer", block: map[string]any{"completion_tokens": 1.5}, ok: false},
		{name: "wrong type", block: map[string]any{"completion_tokens": []any{1}}, ok: false},
		{name: "empty block", block: map[string]any{}, ok: false},
		{name: "not an object", block: nil, ok: false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := OutputTokens(tc.block)
			if ok != tc.ok || got != tc.want {
				t.Fatalf("OutputTokens = (%d, %v), want (%d, %v)", got, ok, tc.want, tc.ok)
			}
		})
	}
}
