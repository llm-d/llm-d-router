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

package request

import (
	"bytes"
	"math/rand/v2"
	"strings"
	"testing"
)

func TestLiteralAnchor(t *testing.T) {
	tests := []struct {
		name    string
		literal string
		want    byte
	}{
		{name: "error", literal: `"error"`, want: 'r'},
		{name: "usage", literal: `"usage"`, want: 'g'},
		{name: "serve", literal: `"serve"`, want: 'v'},
		{name: "no letters falls back to the middle", literal: "___", want: '_'},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			anchor := LiteralAnchor([]byte(tt.literal))
			if anchor < 0 || anchor >= len(tt.literal) {
				t.Fatalf("LiteralAnchor(%q) = %d, out of range", tt.literal, anchor)
			}
			if tt.want != '_' && tt.literal[anchor] != tt.want {
				t.Fatalf("LiteralAnchor(%q) anchors on %q, want %q", tt.literal, tt.literal[anchor], tt.want)
			}
			if tt.want == '_' && tt.literal[anchor] != '_' {
				t.Fatalf("LiteralAnchor(%q) anchors on %q, want any byte", tt.literal, tt.literal[anchor])
			}
		})
	}
}

// TestIndexLiteralMatchesBytesIndex checks IndexLiteral against bytes.Index for
// every literal length it accelerates and for matches at every alignment,
// including matches that straddle an eight-byte word, share a prefix with a
// failed candidate, or start before the first complete word.
func TestIndexLiteralMatchesBytesIndex(t *testing.T) {
	literals := []string{"abc", "aab", "error", `"error"`, "usage", `"usage"`, "abcdefgh", "zzzzzzz"}
	rng := rand.New(rand.NewPCG(1, 2))
	alphabet := []byte("aber ouse\"g:{}_z")

	check := func(data []byte, literal []byte) {
		t.Helper()
		anchor := LiteralAnchor(literal)
		if got, want := IndexLiteral(data, literal, anchor), bytes.Index(data, literal); got != want {
			t.Fatalf("IndexLiteral(%q, %q) = %d, bytes.Index = %d (anchor %d)", data, literal, got, want, anchor)
		}
	}

	for _, lit := range literals {
		literal := []byte(lit)
		for _, padding := range []string{"", " ", "ab", "abcdefg", "eer or "} {
			for offset := 0; offset < len(padding)+2; offset++ {
				data := []byte(padding + strings.Repeat("x", offset) + lit + "tail")
				check(data, literal)
				// A near miss that differs in one byte must not match.
				almost := []byte(padding + strings.Repeat("x", offset) + lit[:len(lit)-1] + "~" + lit)
				check(almost, literal)
			}
			check([]byte(padding), literal)
			check([]byte(padding+"partial-"+lit[:len(lit)-1]), literal)
		}
		for range 200 {
			n := rng.IntN(24)
			data := make([]byte, n)
			for i := range data {
				data[i] = alphabet[rng.IntN(len(alphabet))]
			}
			check(data, literal)
			if n > 0 {
				at := rng.IntN(n)
				data = append(append(append([]byte{}, data[:at]...), literal...), data[at:]...)
				check(data, literal)
			}
		}
	}
}

func TestIndexLiteralShortAndInvalidInputs(t *testing.T) {
	cases := []struct {
		name     string
		data     string
		literal  string
		anchor   int
		expected int
	}{
		{name: "literal_too_short", data: "xxabxx", literal: "ab", anchor: 0, expected: 2},
		{name: "literal_too_long", data: "xxabcdefghixx", literal: "abcdefghi", anchor: 4, expected: 2},
		{name: "data_shorter_than_literal", data: "ab", literal: "abc", anchor: 0, expected: -1},
		{name: "anchor_out_of_range", data: "xxabcxx", literal: "abc", anchor: 3, expected: 2},
		{name: "absent", data: "xxxxxxxxxxxx", literal: "abc", anchor: 0, expected: -1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := IndexLiteral([]byte(tc.data), []byte(tc.literal), tc.anchor); got != tc.expected {
				t.Fatalf("IndexLiteral(%q, %q, %d) = %d, want %d", tc.data, tc.literal, tc.anchor, got, tc.expected)
			}
		})
	}
}

func TestIndexLiteralZeroAllocs(t *testing.T) {
	literal := []byte(`"error"`)
	anchor := LiteralAnchor(literal)
	matcher := NewLiteralMatcher(literal)
	chunk := bytes.Repeat([]byte(`{"choices":[{"delta":{"content":"token stream text"}}]}`), 3)
	allocs := testing.AllocsPerRun(100, func() {
		if IndexLiteral(chunk, literal, anchor) != -1 {
			t.Fatal("unexpected match")
		}
		if matcher.Index(chunk) != -1 {
			t.Fatal("unexpected matcher match")
		}
	})
	if allocs != 0 {
		t.Fatalf("IndexLiteral/LiteralMatcher.Index allocated %.1f times per call, want 0", allocs)
	}
}

func TestLiteralMatcherMatchesBytesIndex(t *testing.T) {
	for _, lit := range []string{"ab", "abc", `"error"`, `"usage"`, "abcdefgh", "abcdefghi"} {
		literal := []byte(lit)
		matcher := NewLiteralMatcher(literal)
		for _, data := range []string{"", "x", lit, "prefix-" + lit + "-suffix", lit[:len(lit)-1] + "~" + lit} {
			got := matcher.Index([]byte(data))
			want := bytes.Index([]byte(data), literal)
			if got != want {
				t.Fatalf("NewLiteralMatcher(%q).Index(%q) = %d, want %d", lit, data, got, want)
			}
		}
	}
}
