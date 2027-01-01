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
	"bytes"
	"encoding/json"
	"errors"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

func TestParseCanonicalTokenIDArrays(t *testing.T) {
	tests := []struct {
		name      string
		input     string
		canonical bool
		want      [][]uint32
		wantErr   string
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
			name:    "fraction is rejected",
			input:   `[1.5]`,
			wantErr: "token id at index 0: expected non-negative integer, got 1.5",
		},
		{
			name:  "empty fraction falls through",
			input: `[1.]`,
		},
		{
			name:    "trailing fraction digits are rejected",
			input:   `[1.01]`,
			wantErr: "token id at index 0: expected non-negative integer, got 1.01",
		},
		{
			name:    "fraction with a zero first digit and more digits is rejected",
			input:   `[1.001]`,
			wantErr: "token id at index 0: expected non-negative integer, got 1.001",
		},
		{
			name:      "exponent after a whole fraction",
			input:     `[1.0e0]`,
			canonical: true,
			want:      [][]uint32{{1}},
		},
		{
			name:      "large exponent after a whole fraction",
			input:     `[1.0e5]`,
			canonical: true,
			want:      [][]uint32{{100000}},
		},
		{
			name:    "negative exponent after a whole fraction is rejected",
			input:   `[1.0e-1]`,
			wantErr: "token id at index 0: expected non-negative integer, got 0.1",
		},
		{
			name:      "exponent",
			input:     `[1e0]`,
			canonical: true,
			want:      [][]uint32{{1}},
		},
		{
			name:      "exponent value",
			input:     `[1.2345e4]`,
			canonical: true,
			want:      [][]uint32{{12345}},
		},
		{
			name:      "digits past uint32 recovered by an exponent",
			input:     `[10000000000e-9]`,
			canonical: true,
			want:      [][]uint32{{10}},
		},
		{
			name:      "negative zero is zero",
			input:     `[-0.0]`,
			canonical: true,
			want:      [][]uint32{{0}},
		},
		{
			name:    "negative is rejected",
			input:   `[-1]`,
			wantErr: "token id at index 0: expected non-negative integer, got -1",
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
			name:    "above MaxUint32 is rejected",
			input:   `[4294967296]`,
			wantErr: "token id at index 0 is above the uint32 range: 4294967296",
		},
		{
			name:    "above MaxUint32 as whole decimal is rejected",
			input:   `[4294967296.0]`,
			wantErr: "token id at index 0 is above the uint32 range: 4294967296",
		},
		{
			name:    "above int range is rejected",
			input:   `[1e19]`,
			wantErr: "token id at index 0: expected non-negative integer, got 1e+19",
		},
		{
			name:  "out of float range falls through",
			input: `[1e400]`,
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
			name:  "string element falls through to the fallback",
			input: `[1,"a, b"]`,
		},
		{
			name:  "bare token keeps the json error",
			input: `[1,NaN]`,
		},
		{
			name:  "null element falls through to the fallback",
			input: `[1,null]`,
		},
		{
			name:    "nested fraction is rejected",
			input:   `[[1.5],[2]]`,
			wantErr: "token id at index 0: expected non-negative integer, got 1.5",
		},
		{
			name:  "empty nested array falls through",
			input: `[[]]`,
		},
		{
			name:  "empty later row falls through",
			input: `[[1],[]]`,
		},
		{
			name:  "triple nesting falls through",
			input: `[[[1]]]`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			data := []byte(tt.input)
			got, ok, err := reqcommon.ParseTokenIDArrays(data)
			assert.Equal(t, tt.canonical, ok)
			if tt.wantErr != "" {
				require.EqualError(t, err, tt.wantErr)
			} else {
				assert.NoError(t, err)
			}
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

			got, ok, err := reqcommon.ParseTokenIDArrays(data)
			require.NoError(t, err)
			require.True(t, ok)

			var raw any
			require.NoError(t, json.Unmarshal(data, &raw))
			legacy, err := parseArrayInput(raw.([]any), "prompt")
			require.NoError(t, err)
			assert.Equal(t, legacy.TokenIDs, got)
		})
	}
}

// TestParseCanonicalTokenIDsNonCanonicalGate pins the two parsers apart: the
// canonical one keeps its uint32 contract, and only the sibling reads the
// other number forms. The gate exists because a caller whose fallback decodes
// into []uint32 (sglanghttp.parseInputIDs) refuses every other form, so a
// fast path that read one would pass on a request the fallback would have
// refused.
func TestParseCanonicalTokenIDsNonCanonicalGate(t *testing.T) {
	tests := []struct {
		input        string
		want         []uint32
		canonical    bool
		nonCanonical bool
	}{
		{input: `[1,2,3]`, want: []uint32{1, 2, 3}, canonical: true, nonCanonical: true},
		{input: `[4294967295]`, want: []uint32{4294967295}, canonical: true, nonCanonical: true},
		{input: `[12345.0]`, want: []uint32{12345}, nonCanonical: true},
		{input: `[1,2.0,3]`, want: []uint32{1, 2, 3}, nonCanonical: true},
		{input: `[0.0]`, want: []uint32{0}, nonCanonical: true},
		{input: `[4294967295.0]`, want: []uint32{4294967295}, nonCanonical: true},
		{input: `[1e0]`, want: []uint32{1}, nonCanonical: true},
		{input: `[1.0e0]`, want: []uint32{1}, nonCanonical: true},
		{input: `[1.2345e4]`, want: []uint32{12345}, nonCanonical: true},
		{input: `[10000000000e-9]`, want: []uint32{10}, nonCanonical: true},
		{input: `[-0.0]`, want: []uint32{0}, nonCanonical: true},
		{input: `[1.5]`},
		{input: `[1.]`},
		{input: `[-1]`},
		{input: `[-0.0e1]`, want: []uint32{0}, nonCanonical: true},
		{input: `[.0]`},
		{input: `[00.0]`},
		{input: `[4294967296.0]`},
		{input: `[1e400]`},
		{input: `[1,"a"]`},
		{input: `[1.0`},
		{input: `[[1.0]]`},
		{input: `[]`},
	}

	for _, tt := range tests {
		t.Run(tt.input, func(t *testing.T) {
			data := []byte(tt.input)
			got, ok := reqcommon.ParseCanonicalTokenIDs(data)
			assert.Equal(t, tt.canonical, ok, "ParseCanonicalTokenIDs")
			if ok {
				assert.Equal(t, tt.want, got)
			}
			got, ok, _ = reqcommon.ParseTokenIDList(data)
			assert.Equal(t, tt.nonCanonical, ok, "ParseTokenIDList")
			if ok {
				assert.Equal(t, tt.want, got)
			}
			const start = len(`{"ids":`)
			body := []byte(`{"ids":` + tt.input + `,"other":[1]}`)
			got, end, ok := reqcommon.ScanCanonicalTokenIDs(body, start)
			assert.Equal(t, tt.canonical, ok, "ScanCanonicalTokenIDs")
			if ok {
				assert.Equal(t, tt.want, got)
				assert.Equal(t, start+len(tt.input), end)
			}
			got, end, ok = reqcommon.ScanTokenIDList(body, start)
			assert.Equal(t, tt.nonCanonical, ok, "ScanTokenIDList")
			if ok {
				assert.Equal(t, tt.want, got)
				assert.Equal(t, start+len(tt.input), end)
			}
		})
	}
}

// TestParseCanonicalTokenIDArraysMatchesAnyFallback asserts the scanner
// accepts exactly the token-ID payloads the []any path accepts, reads the same
// values, and reports for an invalid element the same error the []any path
// reports, so a payload the scanner refuses never needs the []any decode.
func TestParseCanonicalTokenIDArraysMatchesAnyFallback(t *testing.T) {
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
			var refErr error
			var raw any
			if err := json.Unmarshal([]byte(input), &raw); err == nil {
				if arr, isArr := raw.([]any); isArr {
					if res, err := parseArrayInput(arr, "prompt"); err == nil {
						ref = res.TokenIDs
					} else {
						refErr = err
					}
				}
			}

			got, ok, err := reqcommon.ParseTokenIDArrays([]byte(input))
			if ok {
				require.NotNil(t, ref, "fast path accepted what the []any path does not")
				require.NoError(t, err)
				assert.Equal(t, ref, got)
				return
			}
			require.Nil(t, got)
			if err != nil {
				require.Error(t, refErr, "validation error must match an error the []any path reports")
				assert.EqualError(t, err, strings.TrimPrefix(refErr.Error(), "prompt: "))
				return
			}
			// The fallback owns the payload: the []any path errors, or reads
			// a shape that is not token IDs.
			require.True(t, refErr != nil || ref == nil, "fast path refused what the []any path reads as token IDs")
		})
	}
}

// TestParseTokenIDListRejectsNested asserts the flat reader a token_ids field
// uses does not read an array of arrays, which that field cannot hold.
func TestParseTokenIDListRejectsNested(t *testing.T) {
	got, ok, _ := reqcommon.ParseTokenIDList([]byte(`[1,2.0,3e0]`))
	require.True(t, ok)
	assert.Equal(t, []uint32{1, 2, 3}, got)

	_, ok, _ = reqcommon.ParseTokenIDList([]byte(`[[1,2]]`))
	assert.False(t, ok)
}

// TestParseTokenIDFallbackTextIsAllocFree pins that a text payload — the
// common prompt shape — is refused by the opening-byte checks alone: neither
// scanner scans for commas, sizes a []uint32, or otherwise allocates before
// the first element says the payload is not token IDs.
func TestParseTokenIDFallbackTextIsAllocFree(t *testing.T) {
	long := strings.Repeat("a", 1<<20)
	half := strings.Repeat("a", 1<<19)
	commas := strings.Repeat(",", 1<<19)
	payloads := []string{
		`"` + long + `"`,
		`["` + long + `"]`,
		`["` + half + `","` + half + `"]`,
		`["` + commas + `"]`,
		`[["` + commas + `"]]`,
	}
	for _, input := range payloads {
		data := []byte(input)
		_, rowsOK, err := reqcommon.ParseTokenIDArrays(data)
		_, listOK, _ := reqcommon.ParseTokenIDList(data)
		require.False(t, rowsOK)
		require.NoError(t, err)
		require.False(t, listOK)
		allocs := testing.AllocsPerRun(20, func() {
			_, _, _ = reqcommon.ParseTokenIDArrays(data)
			_, _, _ = reqcommon.ParseTokenIDList(data)
		})
		assert.Zero(t, allocs, "text payload %.16s... must cost no allocations", input)
	}
}

func TestParseCanonicalTokenIDArraysUsesContiguousBackingStorage(t *testing.T) {
	got, ok, err := reqcommon.ParseTokenIDArrays([]byte(`[[1,2],[3,4,5],[6]]`))
	require.NoError(t, err)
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

// FuzzParseCanonicalTokenIDArrays cross-checks the hand-written parser against
// encoding/json for arbitrary bytes. It guards two properties:
//   - safety: the fast path never panics and never reports success for input
//     that encoding/json rejects (accepting invalid JSON would be an injection
//     vector), and never reports a validation error for input the reference
//     accepts;
//   - correctness: the fast path never changes what Prompt.UnmarshalJSON
//     produces versus decoding through encoding/json alone.
func FuzzParseCanonicalTokenIDArrays(f *testing.F) {
	seeds := []string{
		`[1,2,3]`, `[[1,2],[3]]`, `[0]`, `[4294967295]`, `[4294967296]`,
		`[1.0]`, `[1e0]`, `[1e10]`, `[-1]`, `[01]`, `[1,2,]`, `[1,,2]`,
		`[1.0e0]`, `[1.0e-1]`, `[00.0]`, `[.0]`, `[-0.0]`,
		`[4294967295.0]`, `[4294967296.0]`, `[1.`, `[1.0`,
		`["a","b"]`, `"hello"`, `"123"`, `123`, `true`, `null`, `{}`, `[]`,
		`[[]]`, `[[1],,[2]]`, `[1,2]/*x*/`, `foo([1,2])`, "[1,2]\x00",
		`[1,2] [3]`, "[ 1,\n\t2 ]", `[[1,2],"x"]`, `[[[1]]]`, `[{}]`,
		`[10000000000e-9]`, `[1.0e5]`, `[1e19]`, `[1e400]`, `[0e0]`,
		`[1,"a, b"]`, `[1,NaN]`, `[1,null]`, `[1.5,NaN]`, `[1.5-2]`,
	}
	for _, s := range seeds {
		f.Add([]byte(s))
	}

	f.Fuzz(func(t *testing.T, data []byte) {
		got, ok, err := reqcommon.ParseTokenIDArrays(data)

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

		var p Prompt
		gotErr := p.UnmarshalJSON(data)
		refP, refErr := referencePromptUnmarshal(data)
		if (gotErr == nil) != (refErr == nil) {
			t.Fatalf("error mismatch for %q: fast=%v ref=%v", data, gotErr, refErr)
		}
		if gotErr == nil && !reflect.DeepEqual(refP, p) {
			t.Fatalf("UnmarshalJSON diverges from reference for %q: fast=%#v ref=%#v", data, p, refP)
		}
		// A direct validation error is one the []any path reports too: the
		// fallback rejects the same element, whatever else the payload holds.
		if err != nil && refErr == nil {
			t.Fatalf("scanner rejected %q with %v but the reference accepts it", data, err)
		}
		// Inside a body, the array ends where the scan says, and what it read is
		// what the parser reads from the array alone.
		// The body is a copy: append could write behind data, which the fuzz
		// minimizer passes with spare capacity.
		body := slices.Concat(bytes.TrimLeft(data, " \t\r\n"), []byte(`,"other":[1]}`))
		scanned, end, scanOK := reqcommon.ScanTokenIDList(body, 0)
		if scanOK {
			if want, ok, _ := reqcommon.ParseTokenIDList(body[:end]); !ok || !json.Valid(body[:end]) || !reflect.DeepEqual(want, scanned) {
				t.Fatalf("ScanTokenIDList read %v from %q, ParseTokenIDList %v, %v", scanned, body[:end], want, ok)
			}
		} else if want, ok, _ := reqcommon.ParseTokenIDList(data); ok {
			t.Fatalf("ScanTokenIDList refused %q, ParseTokenIDList reads %v", data, want)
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

func benchmarkNestedTokenArray(rows, columns int, lastLiteral string) string {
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
			if lastLiteral != "" && row == rows-1 && column == columns-1 {
				body.WriteString(lastLiteral)
			} else {
				body.WriteString("12345")
			}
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
		benchmarkPromptUnmarshalJSON(b, benchmarkNestedTokenArray(1000, 1000, ""))
	})
	// A float-serialized token used to push the whole array through the []any
	// decode; the canonical scanner now reads it.
	b.Run("WholeDecimal/1M", func(b *testing.B) {
		benchmarkPromptUnmarshalJSON(b, benchmarkTokenArray(1_000_000, "12345.0"))
	})
	// Exponent form is not canonical; the scanner reads the literal inline
	// with one json.Valid and one ParseFloat, so it costs the canonical read
	// plus one number parse.
	b.Run("Exponent/1M", func(b *testing.B) {
		benchmarkPromptUnmarshalJSON(b, benchmarkTokenArray(1_000_000, "1.2345e4"))
	})
	// The same element in a nested prompt.
	b.Run("NestedExp/1M", func(b *testing.B) {
		benchmarkPromptUnmarshalJSON(b, benchmarkNestedTokenArray(1000, 1000, "1.2345e4"))
	})
	// A text prompt is the common shape: the opening-byte check refuses it
	// before anything is scanned or allocated, so it costs what the []any
	// decode alone costs.
	b.Run("Text/1M", func(b *testing.B) {
		benchmarkPromptUnmarshalJSON(b, `"`+strings.Repeat("a", 1<<20)+`"`)
	})
	b.Run("TextArray/1M", func(b *testing.B) {
		half := strings.Repeat("a", 1<<19)
		benchmarkPromptUnmarshalJSON(b, `["`+half+`","`+half+`"]`)
	})
}
