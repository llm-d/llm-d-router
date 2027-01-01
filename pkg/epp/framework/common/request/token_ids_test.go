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
