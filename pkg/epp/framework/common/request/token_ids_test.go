/*
Copyright 2026 The Kubernetes Authors.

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
	"encoding/json"
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestParseCanonicalTokenIDArrays(t *testing.T) {
	tests := []struct {
		name      string
		input     string
		canonical bool
		want      [][]uint32
	}{
		{
			name:      "flat integers",
			input:     `[1,2,3]`,
			canonical: true,
			want:      [][]uint32{{1, 2, 3}},
		},
		{
			name:      "zero",
			input:     `[0]`,
			canonical: true,
			want:      [][]uint32{{0}},
		},
		{
			name:      "max uint32",
			input:     `[4294967295]`,
			canonical: true,
			want:      [][]uint32{{4294967295}},
		},
		{
			name:      "whitespace",
			input:     "[ 1,\n\t2 ]",
			canonical: true,
			want:      [][]uint32{{1, 2}},
		},
		{
			name:      "nested integers",
			input:     `[[1,2],[3]]`,
			canonical: true,
			want:      [][]uint32{{1, 2}, {3}},
		},
		{
			name:  "empty array falls through",
			input: `[]`,
		},
		{
			name:      "whole decimal",
			input:     `[1.0]`,
			canonical: true,
			want:      [][]uint32{{1}},
		},
		{
			name:      "whole decimal with trailing zeros",
			input:     `[12345.000]`,
			canonical: true,
			want:      [][]uint32{{12345}},
		},
		{
			name:      "whole decimal mixed with integers",
			input:     `[1,2.0,3]`,
			canonical: true,
			want:      [][]uint32{{1, 2, 3}},
		},
		{
			name:      "nested whole decimals",
			input:     `[[1.0],[2.0,3]]`,
			canonical: true,
			want:      [][]uint32{{1}, {2, 3}},
		},
		{
			name:      "zero whole decimal",
			input:     `[0.0]`,
			canonical: true,
			want:      [][]uint32{{0}},
		},
		{
			name:      "max uint32 as whole decimal",
			input:     `[4294967295.0]`,
			canonical: true,
			want:      [][]uint32{{4294967295}},
		},
		{
			name:  "fraction falls through",
			input: `[1.5]`,
		},
		{
			name:  "empty fraction falls through",
			input: `[1.]`,
		},
		{
			name:  "fraction with trailing digits falls through",
			input: `[1.01]`,
		},
		{
			name:  "fraction with a zero first digit and more digits falls through",
			input: `[1.001]`,
		},
		{
			name:  "exponent after a whole fraction falls through",
			input: `[1.0e0]`,
		},
		{
			name:  "negative exponent after a whole fraction falls through",
			input: `[1.0e-1]`,
		},
		{
			name:  "exponent falls through",
			input: `[1e0]`,
		},
		{
			name:  "negative falls through",
			input: `[-1]`,
		},
		{
			name:  "negative whole decimal falls through",
			input: `[-0.0]`,
		},
		{
			name:  "dot without an integer part falls through",
			input: `[.0]`,
		},
		{
			name:  "leading zeros before a whole decimal fall through",
			input: `[00.0]`,
		},
		{
			name:  "above MaxUint32 falls through",
			input: `[4294967296]`,
		},
		{
			name:  "above MaxUint32 as whole decimal falls through",
			input: `[4294967296.0]`,
		},
		{
			name:  "truncated after the dot falls through",
			input: `[1.`,
		},
		{
			name:  "truncated after the fraction falls through",
			input: `[1.0`,
		},
		{
			name:  "leading zeros fall through",
			input: `[01]`,
		},
		{
			name:  "trailing junk falls through",
			input: `[1,2]true`,
		},
		{
			name:  "numeric strings stay strings",
			input: `["1","2"]`,
		},
		{
			name:  "empty nested array falls through",
			input: `[[]]`,
		},
		{
			name:  "triple nesting falls through",
			input: `[[[1]]]`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			data := []byte(tt.input)
			got, ok := parseCanonicalTokenIDArrays(data)
			assert.Equal(t, tt.canonical, ok)
			if ok {
				require.True(t, json.Valid(data), "fast path must only accept valid JSON")
				assert.Equal(t, tt.want, got)
			} else {
				assert.Nil(t, got)
			}
		})
	}
}

func TestParseCanonicalTokenIDArraysMatchesLegacyPath(t *testing.T) {
	flat := make([]uint32, 1024)
	for i := range flat {
		flat[i] = uint32(i * 7919)
	}
	flat[len(flat)-1] = ^uint32(0)

	nested := make([][]uint32, 32)
	for row := range nested {
		nested[row] = make([]uint32, row+1)
		for column := range nested[row] {
			nested[row][column] = uint32((row+1)*100000 + column)
		}
	}

	for name, input := range map[string]any{
		"flat":   flat,
		"nested": nested,
	} {
		t.Run(name, func(t *testing.T) {
			data, err := json.Marshal(input)
			require.NoError(t, err)

			got, ok := parseCanonicalTokenIDArrays(data)
			require.True(t, ok)

			var raw any
			require.NoError(t, json.Unmarshal(data, &raw))
			legacy, err := parseArrayInput(raw.([]any), "prompt")
			require.NoError(t, err)
			assert.Equal(t, legacy.TokenIDs, got)
		})
	}
}

// TestParseCanonicalTokenIDsWholeDecimalGate pins the two parsers apart: the
// canonical one keeps its uint32 contract, and only the sibling reads a whole
// decimal. The gate exists because a caller whose fallback decodes into []uint32
// (sglanghttp.parseInputIDs) refuses every decimal form, so a fast path that
// accepted one would pass on a request the fallback would have refused.
func TestParseCanonicalTokenIDsWholeDecimalGate(t *testing.T) {
	tests := []struct {
		input     string
		want      []uint32
		canonical bool
		whole     bool
	}{
		{input: `[1,2,3]`, want: []uint32{1, 2, 3}, canonical: true, whole: true},
		{input: `[4294967295]`, want: []uint32{4294967295}, canonical: true, whole: true},
		{input: `[12345.0]`, want: []uint32{12345}, whole: true},
		{input: `[1,2.0,3]`, want: []uint32{1, 2, 3}, whole: true},
		{input: `[0.0]`, want: []uint32{0}, whole: true},
		{input: `[4294967295.0]`, want: []uint32{4294967295}, whole: true},
		{input: `[1.5]`},
		{input: `[1.]`},
		{input: `[1.0e0]`},
		{input: `[1e0]`},
		{input: `[-0.0]`},
		{input: `[.0]`},
		{input: `[00.0]`},
		{input: `[4294967296.0]`},
		{input: `[1.0`},
		{input: `[[1.0]]`},
		{input: `[]`},
	}

	for _, tt := range tests {
		t.Run(tt.input, func(t *testing.T) {
			data := []byte(tt.input)
			got, ok := ParseCanonicalTokenIDs(data)
			assert.Equal(t, tt.canonical, ok, "ParseCanonicalTokenIDs")
			if ok {
				assert.Equal(t, tt.want, got)
			}
			got, ok = ParseWholeDecimalTokenIDs(data)
			assert.Equal(t, tt.whole, ok, "ParseWholeDecimalTokenIDs")
			if ok {
				assert.Equal(t, tt.want, got)
			}
		})
	}
}

// TestParseTokenIDRows asserts the element-by-element fallback accepts exactly
// the token-ID payloads the []any path accepts, and reads the same values, so a
// payload the canonical scanner refuses never needs the []any decode.
func TestParseTokenIDRows(t *testing.T) {
	tests := []string{
		`[1,2,3]`, `[ 1 , 2 ]`, `[1]`, `[0]`,
		`[1.0]`, `[12345.000]`, `[1,2.0,3]`, `[1e0]`, `[1.2345e4]`, `[1.0e0]`,
		`[0.0]`, `[-0.0]`, `[4294967295.0]`, `[4294967296.0]`, `[1e400]`,
		`[1.5]`, `[1.]`, `[.0]`, `[00.0]`, `[-1]`, `[-1.0]`,
		`[null]`, `["1"]`, `[1,"2"]`, `[true]`, `[{}]`,
		`[]`, `[[]]`, `[[1],[2.0]]`, `[[1],[]]`, `[[[1]]]`, `[[1],2]`,
		`[1,2]x`, `[1 2]`, `[1,2,]`, `[1,,2]`, `[1,2]/*x*/`, "[1,2]\x00",
		`1`, `"x"`, `null`, `{}`, `[1] [2]`,
	}

	for _, input := range tests {
		t.Run(input, func(t *testing.T) {
			// The reference is the decoding Prompt.UnmarshalJSON falls back to:
			// the array through []any, then parseArrayInput.
			var ref [][]uint32
			var raw any
			if err := json.Unmarshal([]byte(input), &raw); err == nil {
				if arr, isArr := raw.([]any); isArr {
					if res, err := parseArrayInput(arr, "prompt"); err == nil && res.TokenIDs != nil {
						ref = res.TokenIDs
					}
				}
			}

			got, ok := parseTokenIDRows([]byte(input))
			require.Equal(t, ref != nil, ok, "acceptance must match the []any path")
			if ok {
				assert.Equal(t, ref, got)
			}
		})
	}
}

// TestParseTokenIDListTokensRejectsNested asserts the flat reader a token_ids
// field uses does not read an array of arrays, which that field cannot hold.
func TestParseTokenIDListTokensRejectsNested(t *testing.T) {
	got, ok := parseTokenIDListTokens([]byte(`[1,2.0,3e0]`))
	require.True(t, ok)
	assert.Equal(t, []uint32{1, 2, 3}, got)

	_, ok = parseTokenIDListTokens([]byte(`[[1,2]]`))
	assert.False(t, ok)
}

// TestParseTokenIDFallbackTextIsAllocFree pins that a text payload — the common
// prompt shape — is refused by the opening-byte check alone: no decoder is
// created, so a 1 MiB string is not buffered and discarded, and a string array
// does not size a []uint32 before the first element is refused.
func TestParseTokenIDFallbackTextIsAllocFree(t *testing.T) {
	long := strings.Repeat("a", 1<<20)
	half := strings.Repeat("a", 1<<19)
	payloads := []string{
		`"` + long + `"`,
		`["` + long + `"]`,
		`["` + half + `","` + half + `"]`,
	}
	for _, input := range payloads {
		data := []byte(input)
		_, rowsOK := parseTokenIDRows(data)
		_, listOK := parseTokenIDListTokens(data)
		require.False(t, rowsOK)
		require.False(t, listOK)
		allocs := testing.AllocsPerRun(20, func() {
			parseTokenIDRows(data)
			parseTokenIDListTokens(data)
		})
		assert.Zero(t, allocs, "text payload %.16s... must cost no allocations", input)
	}
}

func TestParseCanonicalTokenIDArraysUsesContiguousBackingStorage(t *testing.T) {
	got, ok := parseCanonicalTokenIDArrays([]byte(`[[1,2],[3,4,5],[6]]`))
	require.True(t, ok)
	require.Len(t, got, 3)

	const totalTokens = 6
	base := reflect.ValueOf(&got[0][0]).Pointer()
	elementSize := reflect.TypeOf(uint32(0)).Size()
	offset := 0
	for _, row := range got {
		require.NotEmpty(t, row)
		assert.Equal(t, len(row), cap(row))
		if gotAddress := reflect.ValueOf(&row[0]).Pointer(); gotAddress != base+uintptr(offset)*elementSize {
			t.Fatalf("row at offset %d does not share the contiguous backing storage", offset)
		}
		offset += len(row)
	}
	assert.Equal(t, totalTokens, offset)

	got[0] = append(got[0], 99)
	assert.Equal(t, []uint32{1, 2, 99}, got[0])
	assert.Equal(t, []uint32{3, 4, 5}, got[1])
}

// referencePromptUnmarshal is Prompt.UnmarshalJSON without the canonical token-ID
// fast path: it decodes through encoding/json only. The fast path is correct iff
// it never changes the observable result of this reference.
func referencePromptUnmarshal(data []byte) (Prompt, error) {
	var raw any
	if err := json.Unmarshal(data, &raw); err != nil {
		return Prompt{}, err
	}
	switch v := raw.(type) {
	case nil:
		return Prompt{}, nil
	case string:
		return Prompt{Raw: v}, nil
	case []any:
		res, err := parseArrayInput(v, "prompt")
		if err != nil {
			return Prompt{}, err
		}
		return Prompt{Strings: res.Strings, TokenIDs: res.TokenIDs}, nil
	default:
		return Prompt{}, errors.New("prompt: must be a string or an array")
	}
}

// FuzzParseCanonicalTokenIDArrays cross-checks the hand-written parser and the
// element-by-element fallback against encoding/json for arbitrary bytes. It
// guards two properties:
//   - safety: neither path never panics and never reports success for input that
//     encoding/json rejects (accepting invalid JSON would be an injection vector);
//   - correctness: neither path changes what Prompt.UnmarshalJSON produces versus
//     decoding through encoding/json alone.
func FuzzParseCanonicalTokenIDArrays(f *testing.F) {
	seeds := []string{
		`[1,2,3]`, `[[1,2],[3]]`, `[0]`, `[4294967295]`, `[4294967296]`,
		`[1.0]`, `[1e0]`, `[1e10]`, `[-1]`, `[01]`, `[1,2,]`, `[1,,2]`,
		`[1.0e0]`, `[1.0e-1]`, `[00.0]`, `[.0]`, `[-0.0]`,
		`[4294967295.0]`, `[4294967296.0]`, `[1.`, `[1.0`,
		`["a","b"]`, `"hello"`, `"123"`, `123`, `true`, `null`, `{}`, `[]`,
		`[[]]`, `[[1],,[2]]`, `[1,2]/*x*/`, `foo([1,2])`, "[1,2]\x00",
		`[1,2] [3]`, "[ 1,\n\t2 ]", `[[1,2],"x"]`, `[[[1]]]`, `[{}]`,
	}
	for _, s := range seeds {
		f.Add([]byte(s))
	}

	f.Fuzz(func(t *testing.T, data []byte) {
		got, ok := parseCanonicalTokenIDArrays(data)

		if ok {
			if !json.Valid(data) {
				t.Fatalf("fast path accepted invalid JSON: %q", data)
			}
			var raw any
			if err := json.Unmarshal(data, &raw); err != nil {
				t.Fatalf("fast path accepted but json.Unmarshal failed: %q: %v", data, err)
			}
			arr, isArr := raw.([]any)
			if !isArr {
				t.Fatalf("fast path accepted non-array %q", data)
			}
			legacy, err := parseArrayInput(arr, "prompt")
			if err != nil {
				t.Fatalf("fast path accepted but legacy path rejected %q: %v", data, err)
			}
			if !reflect.DeepEqual(legacy.TokenIDs, got) {
				t.Fatalf("fast path %v != legacy path %v for %q", got, legacy.TokenIDs, data)
			}
		}

		// The [][]uint32 fallback that runs when the scanner refuses must accept
		// the same payloads for the same values, or Prompt would read a
		// token-ID array differently depending on which path took it.
		if rows, rowOK := parseTokenIDRows(data); rowOK {
			if !json.Valid(data) {
				t.Fatalf("number fallback accepted invalid JSON: %q", data)
			}
			var raw any
			if err := json.Unmarshal(data, &raw); err != nil {
				t.Fatalf("number fallback accepted but json.Unmarshal failed: %q: %v", data, err)
			}
			arr, isArr := raw.([]any)
			if !isArr {
				t.Fatalf("number fallback accepted non-array %q", data)
			}
			legacy, err := parseArrayInput(arr, "prompt")
			if err != nil {
				t.Fatalf("number fallback accepted but legacy path rejected %q: %v", data, err)
			}
			if !reflect.DeepEqual(legacy.TokenIDs, rows) {
				t.Fatalf("number fallback %v != legacy path %v for %q", rows, legacy.TokenIDs, data)
			}
		}

		var p Prompt
		gotErr := p.UnmarshalJSON(data)
		refP, refErr := referencePromptUnmarshal(data)
		if (gotErr == nil) != (refErr == nil) {
			t.Fatalf("error mismatch for %q: fast=%v ref=%v", data, gotErr, refErr)
		}
		if gotErr == nil && !reflect.DeepEqual(refP, p) {
			t.Fatalf("UnmarshalJSON diverges from reference for %q: fast=%#v ref=%#v", data, p, refP)
		}
	})
}

var benchmarkPrompt Prompt

// benchmarkTokenArray builds a flat token-ID array. A non-empty lastLiteral
// replaces the final token, so a benchmark can measure one element written in a
// non-canonical form while the rest of the array stays canonical.
func benchmarkTokenArray(count int, lastLiteral string) string {
	var body strings.Builder
	body.Grow(count*6 + 2)
	body.WriteByte('[')
	for i := 0; i < count; i++ {
		if i > 0 {
			body.WriteByte(',')
		}
		if lastLiteral != "" && i == count-1 {
			body.WriteString(lastLiteral)
		} else {
			body.WriteString("12345")
		}
	}
	body.WriteByte(']')
	return body.String()
}

func benchmarkNestedTokenArray(rows, columns int) string {
	var body strings.Builder
	body.Grow(rows*columns*6 + rows*2 + 2)
	body.WriteByte('[')
	for row := 0; row < rows; row++ {
		if row > 0 {
			body.WriteByte(',')
		}
		body.WriteByte('[')
		for column := 0; column < columns; column++ {
			if column > 0 {
				body.WriteByte(',')
			}
			body.WriteString("12345")
		}
		body.WriteByte(']')
	}
	body.WriteByte(']')
	return body.String()
}

func benchmarkPromptUnmarshalJSON(b *testing.B, tokens string) {
	data := []byte(tokens)
	b.ReportAllocs()
	b.SetBytes(int64(len(data)))
	b.ResetTimer()
	for b.Loop() {
		var p Prompt
		if err := p.UnmarshalJSON(data); err != nil {
			b.Fatal(err)
		}
		benchmarkPrompt = p
	}
}

func BenchmarkPromptUnmarshalJSONTokenIDs(b *testing.B) {
	for _, count := range []int{4 * 1024, 32 * 1024, 256 * 1024, 1_000_000} {
		name := map[int]string{
			4 * 1024:   "4K",
			32 * 1024:  "32K",
			256 * 1024: "256K",
			1_000_000:  "1M",
		}[count]
		tokens := benchmarkTokenArray(count, "")
		b.Run("Flat/"+name, func(b *testing.B) {
			benchmarkPromptUnmarshalJSON(b, tokens)
		})
	}

	b.Run("Nested/1M", func(b *testing.B) {
		benchmarkPromptUnmarshalJSON(b, benchmarkNestedTokenArray(1000, 1000))
	})
	// A float-serialized token used to push the whole array through the []any
	// decode; the canonical scanner now reads it.
	b.Run("WholeDecimal/1M", func(b *testing.B) {
		benchmarkPromptUnmarshalJSON(b, benchmarkTokenArray(1_000_000, "12345.0"))
	})
	// Exponent form is not canonical, so it takes the element-by-element number
	// fallback: no allocation per token, but still the decoder's own cost.
	b.Run("Exponent/1M", func(b *testing.B) {
		benchmarkPromptUnmarshalJSON(b, benchmarkTokenArray(1_000_000, "1.2345e4"))
	})
	// A text prompt is the common shape: the opening-byte check refuses it
	// before a decoder exists, so it costs what the []any decode alone costs.
	b.Run("Text/1M", func(b *testing.B) {
		benchmarkPromptUnmarshalJSON(b, `"`+strings.Repeat("a", 1<<20)+`"`)
	})
	b.Run("TextArray/1M", func(b *testing.B) {
		half := strings.Repeat("a", 1<<19)
		benchmarkPromptUnmarshalJSON(b, `["`+half+`","`+half+`"]`)
	})
}
