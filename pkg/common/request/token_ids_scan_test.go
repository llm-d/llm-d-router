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
			got, ok, err := ParseTokenIDArrays(data)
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
			got, ok := ParseCanonicalTokenIDs(data)
			assert.Equal(t, tt.canonical, ok, "ParseCanonicalTokenIDs")
			if ok {
				assert.Equal(t, tt.want, got)
			}
			got, ok, _ = ParseTokenIDList(data)
			assert.Equal(t, tt.nonCanonical, ok, "ParseTokenIDList")
			if ok {
				assert.Equal(t, tt.want, got)
			}
			const start = len(`{"ids":`)
			body := []byte(`{"ids":` + tt.input + `,"other":[1]}`)
			got, end, ok := ScanCanonicalTokenIDs(body, start)
			assert.Equal(t, tt.canonical, ok, "ScanCanonicalTokenIDs")
			if ok {
				assert.Equal(t, tt.want, got)
				assert.Equal(t, start+len(tt.input), end)
			}
			got, end, ok = ScanTokenIDList(body, start)
			assert.Equal(t, tt.nonCanonical, ok, "ScanTokenIDList")
			if ok {
				assert.Equal(t, tt.want, got)
				assert.Equal(t, start+len(tt.input), end)
			}
		})
	}
}

// TestParseTokenIDListRejectsNested asserts the flat reader a token_ids field
// uses does not read an array of arrays, which that field cannot hold.
func TestParseTokenIDListRejectsNested(t *testing.T) {
	got, ok, _ := ParseTokenIDList([]byte(`[1,2.0,3e0]`))
	require.True(t, ok)
	assert.Equal(t, []uint32{1, 2, 3}, got)

	_, ok, _ = ParseTokenIDList([]byte(`[[1,2]]`))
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
		_, rowsOK, err := ParseTokenIDArrays(data)
		_, listOK, _ := ParseTokenIDList(data)
		require.False(t, rowsOK)
		require.NoError(t, err)
		require.False(t, listOK)
		allocs := testing.AllocsPerRun(20, func() {
			_, _, _ = ParseTokenIDArrays(data)
			_, _, _ = ParseTokenIDList(data)
		})
		assert.Zero(t, allocs, "text payload %.16s... must cost no allocations", input)
	}
}

func TestParseCanonicalTokenIDArraysUsesContiguousBackingStorage(t *testing.T) {
	got, ok, err := ParseTokenIDArrays([]byte(`[[1,2],[3,4,5],[6]]`))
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
